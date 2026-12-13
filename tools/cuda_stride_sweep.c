/* CUDA sparse-read sweep: read throughput against allocation span and access stride.
 *
 * One invocation, one CUDA context. One device allocation of the largest span is filled once
 * by the GPU and reused: every smaller span is a prefix of it. For each (span, stride) pair a
 * kernel reads one 32-bit word at `stride` intervals across the span, in a pseudo-random
 * order, and the tool reports million reads per second. The read is the sparse read of the
 * GM107 big-page report (docs/FIELD-REPORT-gm107-750ti-big-pages.md): 64 blocks of 128
 * threads, slot = (i * 0x9e3779b1) & (slots - 1), one `ld.global.cg.u32` per slot.
 *
 * Two sections:
 *   legacy  the four (span, stride) points of that report: for each span its own allocation,
 *           every slot read once per launch, 64 launches per sample, timed on the host clock
 *           around the launches and one context synchronise. These are measurements at the
 *           same points, not a reproduction of the report's method: its benchmark program is
 *           not in this repository, so its launch count and timing boundary are not confirmed,
 *           and it took the median of five samples where this section takes --reps (default 3).
 *           With few slots (a large stride in a small span) a launch does almost no reads, so
 *           these values include launch overhead. They are kept only for comparison.
 *   sweep   the matrix. Each launch does at least --loads reads whatever the slot count, so
 *           launch overhead does not hide in the result.
 *
 * What the columns mean:
 *   span_bytes          the address range the reads are spread over. NOT the working set.
 *   distinct_addresses  how many different words a launch reads (= slots).
 *   pages_4k/pages_128k how many different 4 KiB / 128 KiB aligned regions those words are in,
 *                       relative to the start of the allocation.
 * The tool measures. It does not assume a page size and does not explain the result.
 *
 * Every measured repetition is checked against the checksum the fill pattern implies; a
 * mismatch is an error (exit 1). The kernel result is stored and summed, so the loads cannot
 * be removed.
 *
 * Build (no CUDA toolkit needed; the kernels are inline PTX):
 *   mkdir -p target/hardware-hello
 *   cc -O2 -Wall -Wextra tools/cuda_stride_sweep.c -ldl -lm -o target/hardware-hello/cuda-stride-sweep
 * Run:
 *   target/hardware-hello/cuda-stride-sweep --label stock-580.178.04 --csv sweep-stock.csv
 *   target/hardware-hello/cuda-stride-sweep --print-matrix      (no GPU: lists the pairs)
 * Exit: 0 complete, 1 error (CUDA, checksum mismatch, CSV output), 2 usage, 3 stopped by
 * --max-seconds (the rows already written are valid).
 *
 * --max-seconds is a cooperative measurement budget. The tool checks it at these execution
 * boundaries: before each legacy span, before the sweep allocation and fill, before each
 * pair, before each repetition, and once more when the last measurement returns. If a check
 * finds the budget used up, the tool starts no further measurement, exits 3 and reports
 * `complete=0`. It does not interrupt a CUDA call that is already running, so a measurement
 * in progress finishes first. The closing SM clock probe, the CUDA teardown and the final
 * output handling come after the last check and are not counted against the budget.
 *
 * The line `# complete=1` is written last: after the CUDA teardown succeeded. A run is good
 * only when that line is present and the exit status is 0.
 */
#define _GNU_SOURCE
#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/utsname.h>
#include <time.h>
#include "cuda_ptx_target.h"

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef uint64_t CUdeviceptr;

enum { BLOCKS = 64, BLOCK_SIZE = 128, LANES = BLOCKS * BLOCK_SIZE };
#define PATTERN_MULTIPLIER 1664525u
#define PATTERN_OFFSET 1013904223u
#define CLOCK_CYCLES 20000000u
#define MAX_SPAN (8ull << 30)
/* Rows and columns of the summary. Spans and strides are powers of two up to MAX_SPAN (2^33),
 * so a range has at most 34 values; main() rejects anything larger before any loop runs. */
enum { SPANS = 40, STRIDES = 40 };
#define STOPPED (-2.0)

/* The three kernels. `.target sm_70` is lowered for older GPUs by cuda_ptx_target.h. */
static const char PTX_KERNELS[] =
    ".version 6.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    "\n"
    ".visible .entry sweep_fill(.param .u64 words, .param .u32 count)\n"
    "{\n"
    "    .reg .u64 %base, %addr, %off;\n"
    "    .reg .u32 %count, %i, %step, %bx, %bd, %tx, %gx, %val;\n"
    "    .reg .pred %p;\n"
    "    ld.param.u64 %base, [words];\n"
    "    ld.param.u32 %count, [count];\n"
    "    mov.u32 %bx, %ctaid.x;\n"
    "    mov.u32 %bd, %ntid.x;\n"
    "    mov.u32 %tx, %tid.x;\n"
    "    mov.u32 %gx, %nctaid.x;\n"
    "    mad.lo.u32 %i, %bx, %bd, %tx;\n"
    "    mul.lo.u32 %step, %gx, %bd;\n"
    "    setp.ge.u32 %p, %i, %count;\n"
    "    @%p bra fill_done;\n"
    "fill_loop:\n"
    "    mad.lo.u32 %val, %i, 1664525, 1013904223;\n"
    "    cvt.u64.u32 %off, %i;\n"
    "    shl.b64 %off, %off, 2;\n"
    "    add.u64 %addr, %base, %off;\n"
    "    st.global.u32 [%addr], %val;\n"
    "    add.u32 %i, %i, %step;\n"
    "    setp.lt.u32 %p, %i, %count;\n"
    "    @%p bra fill_loop;\n"
    "fill_done:\n"
    "    ret;\n"
    "}\n"
    "\n"
    ".visible .entry sweep_read(.param .u64 words, .param .u32 loads, .param .u32 slot_mask,\n"
    "                           .param .u32 stride, .param .u64 out)\n"
    "{\n"
    "    .reg .u64 %base, %outp, %addr, %off;\n"
    "    .reg .u32 %loads, %mask, %stride, %i, %lane, %step, %bx, %bd, %tx, %gx, %slot, %idx, %val, %sum;\n"
    "    .reg .pred %p;\n"
    "    ld.param.u64 %base, [words];\n"
    "    ld.param.u32 %loads, [loads];\n"
    "    ld.param.u32 %mask, [slot_mask];\n"
    "    ld.param.u32 %stride, [stride];\n"
    "    ld.param.u64 %outp, [out];\n"
    "    mov.u32 %bx, %ctaid.x;\n"
    "    mov.u32 %bd, %ntid.x;\n"
    "    mov.u32 %tx, %tid.x;\n"
    "    mov.u32 %gx, %nctaid.x;\n"
    "    mad.lo.u32 %lane, %bx, %bd, %tx;\n"
    "    mul.lo.u32 %step, %gx, %bd;\n"
    "    mov.u32 %sum, 0;\n"
    "    mov.u32 %i, %lane;\n"
    "    setp.ge.u32 %p, %i, %loads;\n"
    "    @%p bra read_store;\n"
    "read_loop:\n"
    "    mul.lo.u32 %slot, %i, 2654435761;\n"
    "    and.b32 %slot, %slot, %mask;\n"
    "    mul.lo.u32 %idx, %slot, %stride;\n"
    "    cvt.u64.u32 %off, %idx;\n"
    "    shl.b64 %off, %off, 2;\n"
    "    add.u64 %addr, %base, %off;\n"
    "    ld.global.cg.u32 %val, [%addr];\n"
    "    add.u32 %sum, %sum, %val;\n"
    "    add.u32 %i, %i, %step;\n"
    "    setp.lt.u32 %p, %i, %loads;\n"
    "    @%p bra read_loop;\n"
    "read_store:\n"
    "    cvt.u64.u32 %off, %lane;\n"
    "    shl.b64 %off, %off, 2;\n"
    "    add.u64 %addr, %outp, %off;\n"
    "    st.global.u32 [%addr], %sum;\n"
    "    ret;\n"
    "}\n"
    "\n"
    ".visible .entry sweep_clock(.param .u64 cycles, .param .u32 target)\n"
    "{\n"
    "    .reg .u64 %ptr, %start, %now, %elapsed, %target64;\n"
    "    .reg .u32 %target;\n"
    "    .reg .pred %p;\n"
    "    ld.param.u64 %ptr, [cycles];\n"
    "    ld.param.u32 %target, [target];\n"
    "    cvt.u64.u32 %target64, %target;\n"
    "    mov.u64 %start, %clock64;\n"
    "clock_loop:\n"
    "    mov.u64 %now, %clock64;\n"
    "    sub.u64 %elapsed, %now, %start;\n"
    "    setp.lt.u64 %p, %elapsed, %target64;\n"
    "    @%p bra clock_loop;\n"
    "    st.global.u64 [%ptr], %elapsed;\n"
    "    ret;\n"
    "}\n";

struct options {
    uint64_t min_span, max_span, min_stride, max_stride, loads, min_slots;
    unsigned reps;
    double max_seconds;
    int device, legacy, print_matrix;
    const char *bdf, *label, *csv, *libcuda;
};

struct cuda {
    CUresult (*init)(unsigned);
    CUresult (*device_get)(CUdevice *, int);
    CUresult (*device_by_bdf)(CUdevice *, const char *);
    CUresult (*device_name)(char *, int, CUdevice);
    CUresult (*device_mem)(size_t *, CUdevice);
    CUresult (*device_attr)(int *, int, CUdevice);
    CUresult (*driver_version)(int *);
    CUresult (*ctx_create)(CUcontext *, unsigned, CUdevice);
    CUresult (*ctx_destroy)(CUcontext);
    CUresult (*ctx_sync)(void);
    CUresult (*mem_info)(size_t *, size_t *);
    CUresult (*module_load)(CUmodule *, const void *);
    CUresult (*module_function)(CUfunction *, CUmodule, const char *);
    CUresult (*module_unload)(CUmodule);
    CUresult (*mem_alloc)(CUdeviceptr *, size_t);
    CUresult (*mem_free)(CUdeviceptr);
    CUresult (*copy_to_host)(void *, CUdeviceptr, size_t);
    CUresult (*launch)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                       unsigned, void *, void **, void **);
    CUresult (*error_name)(CUresult, const char **);
};

static struct cuda cu;
static FILE *csv;
static double started, deadline;

/* What the run holds on the device. main() sets a flag when it acquires a resource and
 * clears it just before it releases that resource itself. */
static struct {
    CUcontext context;
    CUmodule module;
    CUdeviceptr out, words;
    int has_context, has_module, has_out, has_words;
} held;

/* Every exit after an error goes through here. What is still held is released in the order of
 * the normal teardown. Each release is tried once and its result is ignored, and nothing
 * here can call fatal() again, so a failing release cannot loop. The CSV stream is flushed
 * and closed by exit(). */
static void fatal(void) {
    static int entered;
    if (!entered++) {
        if (held.has_words)
            cu.mem_free(held.words);
        if (held.has_out)
            cu.mem_free(held.out);
        if (held.has_module)
            cu.module_unload(held.module);
        if (held.has_context)
            cu.ctx_destroy(held.context);
    }
    exit(1);
}

static void die(const char *what, CUresult status) {
    const char *name = NULL;
    if (cu.error_name)
        cu.error_name(status, &name);
    fprintf(stderr, "error: %s: %s (%d)\n", what, name ? name : "CUDA error", status);
    fatal();
}
#define CU(call) do { CUresult status_ = (call); if (status_) die(#call, status_); } while (0)

static double now(void) {
    struct timespec stamp;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &stamp)) {
        perror("clock_gettime");
        fatal();
    }
    return stamp.tv_sec + stamp.tv_nsec * 1e-9;
}

static void *must_sym(void *lib, const char *name) {
    void *symbol = dlsym(lib, name);
    if (!symbol) {
        fprintf(stderr, "error: libcuda has no %s\n", name);
        exit(1);
    }
    return symbol;
}

static int past_deadline(void) { return now() > deadline; }

/* Every CSV write goes through stdio; its error flag is sticky, so one check after a flush
 * covers the writes before it. */
static void csv_check(void) {
    if (fflush(csv) || ferror(csv)) {
        fprintf(stderr, "error: cannot write the CSV output\n");
        fatal();
    }
}

static int power_of_two(uint64_t value) { return value && !(value & (value - 1)); }

/* A whole decimal number from 0 to `max`, nothing before or after it. */
static int parse_count(const char *text, unsigned long max, unsigned long *out) {
    char *end;
    if (!isdigit((unsigned char)text[0]))
        return 0;
    errno = 0;
    unsigned long value = strtoul(text, &end, 10);
    if (errno || *end || value > max)
        return 0;
    *out = value;
    return 1;
}

/* A finite number of seconds above zero, nothing after it. */
static int parse_seconds(const char *text, double *out) {
    char *end;
    errno = 0;
    double value = strtod(text, &end);
    if (end == text || *end || errno || !isfinite(value) || value <= 0)
        return 0;
    *out = value;
    return 1;
}

static int parse_size(const char *text, uint64_t *out) {
    char *end;
    double value = strtod(text, &end);
    uint64_t scale = 1;
    if (end == text || !isfinite(value) || value <= 0)
        return 0;
    switch (*end) {
    case 'k': case 'K': scale = 1ull << 10; end++; break;
    case 'm': case 'M': scale = 1ull << 20; end++; break;
    case 'g': case 'G': scale = 1ull << 30; end++; break;
    }
    if (*end == 'i') end++;
    if (*end == 'B' || *end == 'b') end++;
    if (*end)
        return 0;
    /* A whole number of bytes that fits: 0.5M is 524288, 256.5 and 1e30 are refused. */
    double bytes = value * (double)scale;
    if (bytes < 1 || bytes > 9223372036854775808.0 || bytes != floor(bytes))
        return 0;
    *out = (uint64_t)bytes;
    return 1;
}

static int compare_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* A pair is measured when the span holds at least min_slots strides. Fewer slots than that
 * is a degenerate case: nearly every read hits the same few words. */
static int pair_valid(const struct options *o, uint64_t span, uint64_t stride) {
    return stride >= 4 && stride <= span && span / stride >= o->min_slots;
}

/* How many pairs the matrix has when its largest span is `top`. */
static unsigned count_pairs(const struct options *o, uint64_t top) {
    unsigned pairs = 0;
    for (uint64_t span = o->min_span; span <= top; span <<= 1)
        for (uint64_t stride = o->min_stride; stride <= o->max_stride; stride <<= 1)
            pairs += pair_valid(o, span, stride);
    return pairs;
}

static double median_of(double *samples, unsigned count) {
    qsort(samples, count, sizeof samples[0], compare_double);
    return count % 2 ? samples[count / 2] : (samples[count / 2 - 1] + samples[count / 2]) / 2;
}

static uint64_t regions(uint64_t span, uint64_t stride, uint64_t region) {
    uint64_t count = stride >= region ? span / stride : span / region;
    return count ? count : 1;
}

/* Sum of the fill pattern over the slots a launch reads, as the kernel sums it (mod 2^32). */
static uint32_t expected_sum(uint64_t slots, uint64_t stride_words, uint64_t visits) {
    uint32_t index_sum = (uint32_t)(slots * (slots - 1) / 2);
    uint32_t once = index_sum * (uint32_t)stride_words * PATTERN_MULTIPLIER + (uint32_t)slots * PATTERN_OFFSET;
    return (uint32_t)visits * once;
}

static void launch(CUfunction function, unsigned grid, unsigned block, void **args) {
    CU(cu.launch(function, grid, 1, 1, block, 1, 1, 0, NULL, args, NULL));
}

/* Seconds per launch for `launches` back-to-back launches of the read kernel. */
static double timed_reads(CUfunction read, void **args, unsigned launches) {
    double start = now();
    for (unsigned i = 0; i < launches; i++)
        launch(read, BLOCKS, BLOCK_SIZE, args);
    CU(cu.ctx_sync());
    return (now() - start) / launches;
}

static int checksum_ok(CUdeviceptr out, uint32_t expected) {
    static uint32_t lanes[LANES];
    uint32_t actual = 0;
    CU(cu.copy_to_host(lanes, out, sizeof lanes));
    for (unsigned i = 0; i < LANES; i++)
        actual += lanes[i];
    if (actual == expected)
        return 1;
    fprintf(stderr, "error: read checksum %08x, expected %08x\n", actual, expected);
    return 0;
}

static double sm_mhz(CUfunction clock, CUdeviceptr out) {
    unsigned target = CLOCK_CYCLES;
    void *args[] = {&out, &target};
    uint64_t observed = 0;
    CU(cu.ctx_sync());
    double start = now();
    launch(clock, 1, 1, args);
    CU(cu.ctx_sync());
    double seconds = now() - start;
    CU(cu.copy_to_host(&observed, out, sizeof observed));
    if (observed < target)
        return 0;
    return (double)observed / seconds / 1e6;
}

static void row(const char *section, uint64_t span, uint64_t stride, uint64_t slots, uint64_t loads,
                unsigned launches, unsigned rep, double seconds) {
    fprintf(csv, "%s,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%u,%u,%.9f,%.4f\n", section,
            (unsigned long long)span, (unsigned long long)stride, (unsigned long long)slots,
            (unsigned long long)slots, (unsigned long long)regions(span, stride, 4096),
            (unsigned long long)regions(span, stride, 131072), (unsigned long long)loads, launches, rep,
            seconds, (double)loads / seconds / 1e6);
}

/* Measures one pair. Returns the median million reads per second, -1 on a checksum mismatch,
 * or STOPPED when the deadline passed before the warm-up or before a repetition (the rows of
 * the repetitions already done stay in the CSV). `legacy` reads every slot once per launch,
 * 64 launches per sample. */
static double measure(const char *section, CUfunction read, CUdeviceptr words, CUdeviceptr out,
                      uint64_t span, uint64_t stride, const struct options *o, int legacy) {
    uint64_t slots = span / stride;
    uint64_t per_launch = legacy || slots > o->loads ? slots : o->loads;
    unsigned loads = (unsigned)per_launch, mask = (unsigned)(slots - 1), stride_words = (unsigned)(stride / 4);
    void *args[] = {&words, &loads, &mask, &stride_words, &out};
    uint32_t expected = expected_sum(slots, stride_words, per_launch / slots);
    double samples[64];
    unsigned reps = o->reps > 64 ? 64 : o->reps;

    if (past_deadline())
        return STOPPED;
    /* Warm-up, also used to size a repetition to about 0.2 s (1 to 64 launches). */
    double warm = timed_reads(read, args, 1);
    if (!checksum_ok(out, expected))
        return -1;
    unsigned launches = 64;
    if (!legacy) {
        double wanted = warm > 0 ? ceil(0.2 / warm) : 64;
        launches = wanted < 1 ? 1 : wanted > 64 ? 64 : (unsigned)wanted;
    }
    for (unsigned rep = 0; rep < reps; rep++) {
        if (past_deadline()) {
            csv_check();
            return STOPPED;
        }
        double seconds = timed_reads(read, args, launches);
        if (!checksum_ok(out, expected))
            return -1;
        row(section, span, stride, slots, per_launch, launches, rep, seconds);
        samples[rep] = (double)per_launch / seconds / 1e6;
    }
    csv_check();
    return median_of(samples, reps);
}

static void usage(const char *program) {
    fprintf(stderr,
            "usage: %s [--device N | --bdf DDDD:BB:DD.F] [--label TEXT] [--csv FILE]\n"
            "          [--min-span SIZE] [--max-span SIZE] [--min-stride SIZE] [--max-stride SIZE]\n"
            "          [--loads N] [--min-slots N] [--reps N] [--max-seconds S] [--no-legacy]\n"
            "          [--libcuda PATH] [--print-matrix]\n"
            "Sizes are powers of two and take K, M or G. Defaults: spans 1M to 1G, strides 256 to 2M,\n"
            "--loads 1048576, --min-slots 16, --reps 3, --max-seconds 900.\n"
            "--max-seconds is checked between CUDA operations; one that is running is not interrupted.\n",
            program);
}

static void print_identity(const struct options *o, CUdevice dev, int cc_major, int cc_minor) {
    char name[128] = "unknown", line[256] = "";
    size_t total = 0;
    int value = 0, bus = -1, slot = -1, domain = -1, clock_khz = -1, memory_khz = -1, driver = 0;
    struct utsname host;
    cu.device_name(name, sizeof name, dev);
    cu.device_mem(&total, dev);
    cu.driver_version(&driver);
    if (!cu.device_attr(&value, 13, dev)) clock_khz = value;      /* CLOCK_RATE */
    if (!cu.device_attr(&value, 36, dev)) memory_khz = value;     /* MEMORY_CLOCK_RATE */
    if (!cu.device_attr(&value, 33, dev)) bus = value;            /* PCI_BUS_ID */
    if (!cu.device_attr(&value, 34, dev)) slot = value;           /* PCI_DEVICE_ID */
    if (!cu.device_attr(&value, 50, dev)) domain = value;         /* PCI_DOMAIN_ID */
    fprintf(csv, "# tool=cuda_stride_sweep version=1\n");
    fprintf(csv, "# label=%s\n", o->label);
    fprintf(csv, "# gpu=%s compute_capability=%d.%d total_memory_bytes=%llu pci=%04x:%02x:%02x.0\n", name,
            cc_major, cc_minor, (unsigned long long)total, (unsigned)domain, (unsigned)bus, (unsigned)slot);
    fprintf(csv, "# cuda_driver_version=%d attribute_clock_rate_khz=%d attribute_memory_clock_rate_khz=%d\n",
            driver, clock_khz, memory_khz);
    FILE *version = fopen("/proc/driver/nvidia/version", "r");
    if (version) {
        if (fgets(line, sizeof line, version))
            line[strcspn(line, "\n")] = 0;
        fclose(version);
    }
    fprintf(csv, "# proc_driver_nvidia_version=%s\n", line[0] ? line : "absent");
    FILE *rs = fopen("/sys/module/nvidia_rs/initstate", "r");
    fprintf(csv, "# nvidia_rs_module=%s\n", rs ? "loaded" : "absent");
    if (rs)
        fclose(rs);
    if (!uname(&host))
        fprintf(csv, "# kernel=%s machine=%s\n", host.release, host.machine);
    fprintf(csv, "# grid=%dx%d lanes=%d loads_per_launch_min=%llu reps=%u min_slots=%llu\n", BLOCKS, BLOCK_SIZE,
            LANES, (unsigned long long)o->loads, o->reps, (unsigned long long)o->min_slots);
}

int main(int argc, char **argv) {
    struct options o = {
        .min_span = 1ull << 20, .max_span = 1ull << 30, .min_stride = 256, .max_stride = 2ull << 20,
        .loads = 1ull << 20, .min_slots = 16, .reps = 3, .max_seconds = 900, .device = 0, .legacy = 1,
        .label = "unlabelled", .libcuda = "libcuda.so.1",
    };
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        uint64_t *size = !strcmp(a, "--min-span") ? &o.min_span : !strcmp(a, "--max-span") ? &o.max_span :
                         !strcmp(a, "--min-stride") ? &o.min_stride : !strcmp(a, "--max-stride") ? &o.max_stride :
                         !strcmp(a, "--loads") ? &o.loads : !strcmp(a, "--min-slots") ? &o.min_slots : NULL;
        if (size) {
            if (!v || !parse_size(v, size) || !power_of_two(*size)) {
                fprintf(stderr, "error: %s needs a power-of-two size\n", a);
                return 2;
            }
            i++;
        } else if (!strcmp(a, "--no-legacy")) {
            o.legacy = 0;
        } else if (!strcmp(a, "--print-matrix")) {
            o.print_matrix = 1;
        } else if (v && (!strcmp(a, "--device") || !strcmp(a, "--reps"))) {
            unsigned long count;
            if (!parse_count(v, a[2] == 'd' ? INT_MAX : 64, &count)) {
                fprintf(stderr, "error: %s needs a whole number%s\n", a, a[2] == 'd' ? "" : " from 1 to 64");
                return 2;
            }
            if (a[2] == 'd')
                o.device = (int)count;
            else
                o.reps = (unsigned)count;
            i++;
        } else if (v && !strcmp(a, "--bdf")) {
            o.bdf = v; i++;
        } else if (v && !strcmp(a, "--label")) {
            o.label = v; i++;
        } else if (v && !strcmp(a, "--csv")) {
            o.csv = v; i++;
        } else if (v && !strcmp(a, "--libcuda")) {
            o.libcuda = v; i++;
        } else if (v && !strcmp(a, "--max-seconds")) {
            if (!parse_seconds(v, &o.max_seconds)) {
                fprintf(stderr, "error: --max-seconds needs a finite number above zero\n");
                return 2;
            }
            i++;
        } else {
            usage(argv[0]);
            return 2;
        }
    }
    /* max_stride <= MAX_SPAN keeps `stride <<= 1` from wrapping to zero and the summary inside
     * its STRIDES columns; a stride above the largest span has no valid pair anyway. */
    if (o.min_span > o.max_span || o.min_stride > o.max_stride || o.min_stride < 4 || o.max_span > MAX_SPAN ||
        o.max_stride > MAX_SPAN || o.reps < 1 || o.reps > 64 || o.loads < LANES || o.loads > (1ull << 30) ||
        o.min_slots < 1 || o.max_seconds <= 0 || strpbrk(o.label, ",\n")) {
        fprintf(stderr, "error: invalid range, repetition count, load count or label\n");
        return 2;
    }

    unsigned pairs = count_pairs(&o, o.max_span);
    if (o.print_matrix) {
        puts("span_bytes,stride_bytes,slots,distinct_addresses,pages_4k,pages_128k");
        for (uint64_t span = o.min_span; span <= o.max_span; span <<= 1)
            for (uint64_t stride = o.min_stride; stride <= o.max_stride; stride <<= 1)
                if (pair_valid(&o, span, stride))
                    printf("%llu,%llu,%llu,%llu,%llu,%llu\n", (unsigned long long)span,
                           (unsigned long long)stride, (unsigned long long)(span / stride),
                           (unsigned long long)(span / stride), (unsigned long long)regions(span, stride, 4096),
                           (unsigned long long)regions(span, stride, 131072));
        fprintf(stderr, "%u pairs\n", pairs);
        return 0;
    }
    if (!pairs) {
        fprintf(stderr, "error: no valid (span, stride) pair in the given ranges\n");
        return 2;
    }

    void *lib = dlopen(o.libcuda, RTLD_NOW);
    if (!lib) {
        fprintf(stderr, "error: dlopen(%s): %s\n", o.libcuda, dlerror());
        return 1;
    }
    cu.init = must_sym(lib, "cuInit");
    cu.device_get = must_sym(lib, "cuDeviceGet");
    cu.device_by_bdf = must_sym(lib, "cuDeviceGetByPCIBusId");
    cu.device_name = must_sym(lib, "cuDeviceGetName");
    cu.device_mem = must_sym(lib, "cuDeviceTotalMem_v2");
    cu.device_attr = must_sym(lib, "cuDeviceGetAttribute");
    cu.driver_version = must_sym(lib, "cuDriverGetVersion");
    cu.ctx_create = must_sym(lib, "cuCtxCreate_v2");
    cu.ctx_destroy = must_sym(lib, "cuCtxDestroy_v2");
    cu.ctx_sync = must_sym(lib, "cuCtxSynchronize");
    cu.mem_info = must_sym(lib, "cuMemGetInfo_v2");
    cu.module_load = must_sym(lib, "cuModuleLoadData");
    cu.module_function = must_sym(lib, "cuModuleGetFunction");
    cu.module_unload = must_sym(lib, "cuModuleUnload");
    cu.mem_alloc = must_sym(lib, "cuMemAlloc_v2");
    cu.mem_free = must_sym(lib, "cuMemFree_v2");
    cu.copy_to_host = must_sym(lib, "cuMemcpyDtoH_v2");
    cu.launch = must_sym(lib, "cuLaunchKernel");
    cu.error_name = dlsym(lib, "cuGetErrorName");

    csv = stdout;
    if (o.csv && !(csv = fopen(o.csv, "w"))) {
        perror(o.csv);
        return 1;
    }
    started = now();
    deadline = started + o.max_seconds;
    CUdevice dev;
    CUcontext context;
    CUmodule module;
    CUfunction fill, read, clock;
    CUdeviceptr out, words;
    int cc_major = 0, cc_minor = 0, stopped = 0, failed = 0;
    size_t free_bytes = 0, total_bytes = 0;

    CU(cu.init(0));
    if (o.bdf)
        CU(cu.device_by_bdf(&dev, o.bdf));
    else
        CU(cu.device_get(&dev, o.device));
    CU(cu.device_attr(&cc_major, 75, dev));
    CU(cu.device_attr(&cc_minor, 76, dev));
    print_identity(&o, dev, cc_major, cc_minor);
    CU(cu.ctx_create(&context, 0, dev));
    held.context = context;
    held.has_context = 1;
    char *ptx = strdup(PTX_KERNELS);
    if (!ptx) {
        perror("strdup");
        fatal();
    }
    ptx_retarget(ptx, cc_major, cc_minor);
    CU(cu.module_load(&module, ptx));
    held.module = module;
    held.has_module = 1;
    free(ptx);
    CU(cu.module_function(&fill, module, "sweep_fill"));
    CU(cu.module_function(&read, module, "sweep_read"));
    CU(cu.module_function(&clock, module, "sweep_clock"));
    CU(cu.mem_alloc(&out, LANES * sizeof(uint32_t)));
    held.out = out;
    held.has_out = 1;
    CU(cu.mem_info(&free_bytes, &total_bytes));
    fprintf(csv, "# memory_free_bytes=%llu memory_total_bytes=%llu\n", (unsigned long long)free_bytes,
            (unsigned long long)total_bytes);
    fprintf(csv, "# sm_mhz_before=%.4f\n", sm_mhz(clock, out));
    fputs("section,span_bytes,stride_bytes,slots,distinct_addresses,pages_4k,pages_128k,loads_per_launch,"
          "launches,rep,seconds_per_launch,mreads_per_s\n", csv);

    /* The four points of the GM107 big-page report, each span with its own allocation. */
    static const uint64_t legacy_spans[] = {64ull << 20, 1ull << 30}, legacy_strides[] = {4096, 131072};
    double legacy_result[2][2] = {{0}};
    for (unsigned s = 0; o.legacy && s < 2 && !failed && !stopped; s++) {
        uint64_t span = legacy_spans[s];
        if (past_deadline()) {
            stopped = 1;
            break;
        }
        unsigned count = (unsigned)(span / 4);
        void *fill_args[] = {&words, &count};
        if (span > o.max_span || cu.mem_alloc(&words, span)) {
            fprintf(csv, "# legacy span %llu skipped (above --max-span or allocation failed)\n",
                    (unsigned long long)span);
            continue;
        }
        held.words = words;
        held.has_words = 1;
        fprintf(csv, "# legacy allocation span=%llu va=0x%llx\n", (unsigned long long)span,
                (unsigned long long)words);
        launch(fill, BLOCKS, BLOCK_SIZE, fill_args);
        CU(cu.ctx_sync());
        for (unsigned t = 0; t < 2 && !failed && !stopped; t++) {
            double result = measure("legacy", read, words, out, span, legacy_strides[t], &o, 1);
            if (result == STOPPED)
                stopped = 1;
            else if (result < 0)
                failed = 1;
            else
                legacy_result[s][t] = result;
        }
        held.has_words = 0;
        CU(cu.mem_free(words));
    }

    /* The sweep: one allocation of the largest span that fits, every span a prefix of it. */
    uint64_t top = o.max_span;
    if (!failed && !stopped && past_deadline())
        stopped = 1;
    while (!failed && !stopped && cu.mem_alloc(&words, top)) {
        fprintf(csv, "# allocation of %llu bytes failed; largest span halved\n", (unsigned long long)top);
        top >>= 1;
        /* The smaller matrix must still have a pair: an empty sweep is an error, not a result.
         * `failed` ends this loop and skips the sweep; the teardown below still runs. */
        if (top < o.min_span || !count_pairs(&o, top)) {
            fprintf(stderr, "error: no device allocation fits a span that has a valid (span, stride) pair\n");
            failed = 1;
        }
    }
    static double median[SPANS][STRIDES];
    if (!failed && !stopped) { /* the loop above ended with an allocation */
        held.words = words;
        held.has_words = 1;
    }
    if (!failed && !stopped && past_deadline()) {
        held.has_words = 0;
        CU(cu.mem_free(words));
        stopped = 1;
    }
    if (!failed && !stopped) {
        unsigned count = (unsigned)(top / 4);
        void *fill_args[] = {&words, &count};
        fprintf(csv, "# sweep allocation span=%llu va=0x%llx\n", (unsigned long long)top,
                (unsigned long long)words);
        launch(fill, BLOCKS, BLOCK_SIZE, fill_args);
        CU(cu.ctx_sync());
        unsigned si = 0;
        for (uint64_t span = o.min_span; span <= top && !failed && !stopped; span <<= 1, si++) {
            unsigned ti = 0;
            for (uint64_t stride = o.min_stride; stride <= o.max_stride && !failed; stride <<= 1, ti++) {
                if (!pair_valid(&o, span, stride))
                    continue;
                double result = measure("sweep", read, words, out, span, stride, &o, 0);
                if (result == STOPPED) {
                    stopped = 1;
                    break;
                }
                if (result < 0)
                    failed = 1;
                else
                    median[si][ti] = result;
            }
        }
        held.has_words = 0;
        CU(cu.mem_free(words));
        /* The last measurement can itself run past the deadline: that run is not complete. */
        if (!failed && !stopped && past_deadline())
            stopped = 1;
    }
    fprintf(csv, "# sm_mhz_after=%.4f\n", sm_mhz(clock, out));
    held.has_out = 0;
    CU(cu.mem_free(out));
    held.has_module = 0;
    CU(cu.module_unload(module));
    held.has_context = 0;
    CU(cu.ctx_destroy(context));
    /* Last line, after the teardown: a failed teardown leaves no completion record. */
    fprintf(csv, "# complete=%d elapsed_seconds=%.1f\n", !failed && !stopped, now() - started);
    csv_check();
    if (csv != stdout && fclose(csv)) {
        perror(o.csv);
        return 1;
    }

    /* Human-readable summary: median million reads per second. */
    if (!failed) {
        if (o.legacy) {
            fprintf(stderr, "\nsummary of the legacy points (every slot once per launch; small slot counts include launch overhead)\n");
            for (unsigned s = 0; s < 2; s++)
                for (unsigned t = 0; t < 2; t++)
                    if (legacy_result[s][t] > 0)
                        fprintf(stderr, "  span %5llu MiB  stride %4llu KiB  %10.2f Mreads/s\n",
                                (unsigned long long)(legacy_spans[s] >> 20),
                                (unsigned long long)(legacy_strides[t] >> 10), legacy_result[s][t]);
        }
        fprintf(stderr, "\nsummary of the sweep: median Mreads/s (rows: span, columns: stride in bytes; '-' = not measured)\n%10s",
                "span");
        for (uint64_t stride = o.min_stride; stride <= o.max_stride; stride <<= 1)
            fprintf(stderr, "%9llu", (unsigned long long)stride);
        fputc('\n', stderr);
        unsigned si = 0;
        for (uint64_t span = o.min_span; span <= top; span <<= 1, si++) {
            unsigned ti = 0;
            fprintf(stderr, "%6lluMiB ", (unsigned long long)(span >> 20));
            for (uint64_t stride = o.min_stride; stride <= o.max_stride; stride <<= 1, ti++) {
                if (median[si][ti] > 0)
                    fprintf(stderr, "%9.1f", median[si][ti]);
                else
                    fprintf(stderr, "%9s", "-");
            }
            fputc('\n', stderr);
        }
    }
    if (stopped)
        fprintf(stderr, "stopped by --max-seconds; the rows written are valid\n");
    return failed ? 1 : stopped ? 3 : 0;
}
