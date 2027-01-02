/* SPDX-License-Identifier: GPL-2.0-only */
/* Build with cc -std=gnu11 -I. bridge_fixture.c in this directory. */
#include "linux/types.h"
#include <stdlib.h>

#define PCI_NUM_RESET_METHODS 8
#define GFP_KERNEL 0
#define kvzalloc(size, flags) calloc(1, size)
#define kvfree free
#define pr_info_ratelimited(...) ((void)0)

#include "../../kernel-open/nvidia/vgpu_bridge.c"

static const u64 address = UINT64_C(0x123456789);
static u8 data[7];
static u32 value;
static int calls;
static void *page;

static void check(void *opaque, u64 offset)
{
	assert(opaque == &calls && offset == address);
	calls++;
}

static int read_data(void *opaque, u64 offset, void *dst, size_t len)
{
	check(opaque, offset);
	assert(dst == data && len == sizeof(data));
	return -EIO;
}

static int write_data(void *opaque, u64 offset, const void *src, size_t len)
{
	check(opaque, offset);
	assert(src == data && len == sizeof(data));
	return -EFAULT;
}

static int prepare(void *opaque, u64 offset, size_t len, void **out)
{
	check(opaque, offset);
	assert(len == sizeof(data) && out == &page);
	*out = &value;
	return 0;
}

static void finish(void *opaque, u64 offset, void *ptr, const void *src, size_t len)
{
	check(opaque, offset);
	assert(ptr == &value && src == data && len == sizeof(data));
}

static int read_bar(void *opaque, u64 offset, u32 *out)
{
	check(opaque, offset);
	assert(out == &value);
	*out = 42;
	return -EBUSY;
}

static int write_bar(void *opaque, u64 offset, u32 val)
{
	check(opaque, offset);
	assert(val == 42);
	return -ERANGE;
}

static void irq(void *opaque, u32 vector)
{
	assert(opaque == &calls && vector == 17);
	calls++;
}

static void check_guards(struct nv_rs_vgpu *ctx)
{
	assert(nv_rs_vgpu_cb_dma_read(ctx, address, data, sizeof(data)) == -EINVAL);
	assert(nv_rs_vgpu_cb_dma_write(ctx, address, data, sizeof(data)) == -EINVAL);
	assert(nv_rs_vgpu_cb_prepare_setup_response(ctx, address, sizeof(data), &page) == -EINVAL);
	nv_rs_vgpu_cb_finish_setup_response(ctx, address, page, data, sizeof(data));
	assert(nv_rs_vgpu_cb_fbmem_read(ctx, address, data, sizeof(data)) == -ENODEV);
	assert(nv_rs_vgpu_cb_fbmem_write(ctx, address, data, sizeof(data)) == -ENODEV);
	assert(nv_rs_vgpu_cb_hw_bar0_read32(ctx, address, &value) == -ENODEV);
	assert(nv_rs_vgpu_cb_hw_bar0_write32(ctx, address, 42) == -ENODEV);
	nv_rs_vgpu_cb_inject_irq(ctx, 17);
	assert(calls == 0);
}

int main(void)
{
	struct nv_rs_vgpu empty = { 0 };
	struct nv_rs_vgpu ctx = {
		.opaque = &calls,
		.ops = {
			.read_guest_dma = read_data,
			.write_guest_dma = write_data,
			.prepare_setup_response = prepare,
			.finish_setup_response = finish,
			.read_guest_fbmem = read_data,
			.write_guest_fbmem = write_data,
			.hw_bar0_read32 = read_bar,
			.hw_bar0_write32 = write_bar,
			.inject_irq = irq,
		},
	};

	check_guards(NULL);
	check_guards(&empty);
	assert(nv_rs_vgpu_cb_hw_bar0_read32(&ctx, address, NULL) == -ENODEV);
	assert(nv_rs_vgpu_cb_prepare_setup_response(&ctx, address, sizeof(data), NULL) == -EINVAL);
	ctx.ops.finish_setup_response = NULL;
	assert(nv_rs_vgpu_cb_prepare_setup_response(&ctx, address, sizeof(data), &page) == -EINVAL);
	ctx.ops.finish_setup_response = finish;
	assert(calls == 0 && page == NULL);

	assert(nv_rs_vgpu_cb_dma_read(&ctx, address, data, sizeof(data)) == -EIO);
	assert(nv_rs_vgpu_cb_dma_write(&ctx, address, data, sizeof(data)) == -EFAULT);
	assert(nv_rs_vgpu_cb_prepare_setup_response(&ctx, address, sizeof(data), &page) == 0);
	assert(page == &value);
	nv_rs_vgpu_cb_finish_setup_response(&ctx, address, page, data, sizeof(data));
	assert(nv_rs_vgpu_cb_fbmem_read(&ctx, address, data, sizeof(data)) == -EIO);
	assert(nv_rs_vgpu_cb_fbmem_write(&ctx, address, data, sizeof(data)) == -EFAULT);
	assert(nv_rs_vgpu_cb_hw_bar0_read32(&ctx, address, &value) == -EBUSY);
	assert(value == 42);
	assert(nv_rs_vgpu_cb_hw_bar0_write32(&ctx, address, value) == -ERANGE);
	nv_rs_vgpu_cb_inject_irq(&ctx, 17);
	assert(calls == 9);
	return 0;
}
