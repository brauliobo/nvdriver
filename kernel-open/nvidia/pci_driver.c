// SPDX-License-Identifier: MIT
/* Opt-in ownership path. A bound PCI device is not a CUDA-ready GPU. */
#include <linux/pci.h>
#include <linux/delay.h>
#include <linux/jiffies.h>
#include <linux/list.h>
#include <linux/pm.h>
#include <linux/pm_runtime.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/slab.h>
#include <linux/string.h>
#include <linux/wait.h>
#include <linux/workqueue.h>
#include "pci_adapter.h"
#include "pci_driver.h"
#include "platform_driver.h"
#include "sriov_reveal.h"
#include "gpu_owner.h"
#include "rmapi_node.h"
#include "hwmon_adapter.h"
extern bool nv_rs_pci_admitted(u8 class, u32 subclass, u16 vendor, u16 device,
                               u16 subvendor, u16 subdevice);
extern int nv_rs_gpu_pm_suspend_begin(void *storage, u32 action,
                                      bool runtime_was_active, u32 *out_gpu_id);
extern void nv_rs_gpu_pm_suspend_rollback(void *storage);
extern void nv_rs_gpu_pm_abort_reset_required(void *storage);
extern void nv_rs_gpu_pm_abort_resume_reset_required(void *storage);
extern void nv_rs_gpu_pm_clear_reset_required(void *storage);
extern bool nv_rs_gpu_pm_take_modeset_resume_pending(void *storage);
extern int nv_rs_gpu_pm_resume_begin(void *storage, u32 *out_flags,
                                     u32 *out_gpu_id);
extern void nv_rs_gpu_pm_resume_finish(void *storage);
extern int nv_rs_gpu_pm_runtime_suspend(void *storage, bool runtime_was_active);
extern int nv_rs_gpu_pm_runtime_resume(void *storage, u32 *out_flags);
extern void nv_rs_gpu_pm_runtime_resume_finish(void *storage);
extern void nv_rs_gpu_pm_runtime_resume_abort(void *storage);
extern int nv_rs_gpu_pm_verify_alive(void *storage);
extern bool nv_rs_engine_quiescence_confirmed(u32 gpu_id);
extern int nv_rs_engine_confirm_pt_quiescence_after_reset(u32 gpu_id, void *pci,
                                                          bool hw_reset_verified);
extern void nv_rs_modeset_notify_suspend(u32 gpu_id);
extern void nv_rs_modeset_notify_resume(u32 gpu_id);

#define NV_RS_PM_ACTION_HIBERNATE 0u
#define NV_RS_PM_ACTION_STANDBY   1u
#define NV_RS_PM_RESUME_RESTART_RUNTIME (1u << 1)
#ifdef NV_RS_PCI_TEST_EDU
static char *pci_target = "";
#else
static char *pci_target = "*";
#endif
module_param(pci_target, charp, 0400);
MODULE_PARM_DESC(pci_target, "Explicit BDF (or comma-separated BDF list, or * [default]) for ownership/bring-up; empty acquires no GPUs");

static bool nv_rs_pci_target_matches(const char *target, const char *bdf)
{
    size_t bdf_len;
    const char *p;

    if (!target || !target[0] || !bdf)
        return false;
    if (target[0] == '*' && target[1] == '\0')
        return true;
    bdf_len = strlen(bdf);
    p = target;
    while (*p) {
        const char *comma = strchr(p, ',');
        size_t tok_len = comma ? (size_t)(comma - p) : strlen(p);
        if (tok_len == bdf_len && strncmp(p, bdf, bdf_len) == 0)
            return true;
        if (!comma)
            break;
        p = comma + 1;
    }
    return false;
}
/* Register reads for the RM API device node: the locked BAR0 read of the PCI lease. The
 * node only reads (rmapi_node.h); the lease reference taken at probe is dropped by it. */
static int nv_rs_rmapi_read32(void *cookie, u64 offset, u32 *value)
{
    return nv_rs_pci_read32(cookie, offset, value);
}
static void nv_rs_rmapi_release(void *cookie)
{
    nv_rs_pci_put(cookie);
}
#ifdef CONFIG_PCI_IOV
static struct pci_driver nv_rs_driver;
static struct workqueue_struct *nv_rs_sriov_wq;
static DEFINE_MUTEX(nv_rs_sriov_guard_lock);
static LIST_HEAD(nv_rs_sriov_disabling_list);
static DECLARE_WAIT_QUEUE_HEAD(nv_rs_sriov_drain_wq);

struct nv_rs_sriov_disable_work {
    struct delayed_work dwork;
    struct list_head node;
    struct pci_dev *pdev;
};

static bool nv_rs_sriov_disabling_empty(void)
{
    bool empty;

    mutex_lock(&nv_rs_sriov_guard_lock);
    empty = list_empty(&nv_rs_sriov_disabling_list);
    mutex_unlock(&nv_rs_sriov_guard_lock);
    return empty;
}

static void nv_rs_sriov_drain_and_destroy_wq(void)
{
    if (!nv_rs_sriov_wq)
        return;
    /* Wait for all tracked deferred VF teardowns (including any armed 10 ms
     * delayed_work retry timers) to complete and unlink themselves before
     * calling destroy_workqueue(), since destroy_workqueue() on Linux 6.6
     * does not drain timer-pending delayed work. */
    wait_event(nv_rs_sriov_drain_wq, nv_rs_sriov_disabling_empty());
    destroy_workqueue(nv_rs_sriov_wq);
    nv_rs_sriov_wq = NULL;
}

static bool nv_rs_sriov_teardown_pending(const struct pci_dev *pdev)
{
    struct nv_rs_sriov_disable_work *dw;
    bool pending = false;

    mutex_lock(&nv_rs_sriov_guard_lock);
    list_for_each_entry(dw, &nv_rs_sriov_disabling_list, node) {
        if (dw->pdev == pdev) {
            pending = true;
            break;
        }
    }
    mutex_unlock(&nv_rs_sriov_guard_lock);
    return pending;
}
#endif

/* Capture PCI config space only while Bus Master is disabled so that
 * pci_restore_state() during AER slot_reset or PM resume can never
 * re-enable PCI_COMMAND_MASTER before recovery checks complete. */
static void nv_rs_pci_save_state_no_master(struct pci_dev *pdev)
{
    pci_clear_master(pdev);
    pci_save_state(pdev);
}

static int nv_rs_probe(struct pci_dev *pdev, const struct pci_device_id *id)
{
    struct nv_rs_gpu_owner *owner;
    struct nv_rs_pci *lease;
    struct nv_rs_probe_info info;
    int error;
    (void)id;
    if (!nv_rs_pci_target_matches(pci_target, pci_name(pdev))) return -ENODEV;
#ifdef CONFIG_PCI_IOV
    if (nv_rs_sriov_teardown_pending(pdev)) {
        dev_info(&pdev->dev,
                 "deferring PF probe while prior deferred SR-IOV teardown is in progress\n");
        return -EBUSY;
    }
#endif
    if (!nv_rs_pci_admitted((pdev->class >> 16) & 0xff,
            (pdev->class >> 8) & 0xff, pdev->vendor, pdev->device,
            pdev->subsystem_vendor, pdev->subsystem_device)) {
        dev_info(&pdev->dev,
                 "nvdriver: pci_admitted rejected class=0x%02x subclass=0x%02x vendor=0x%04x device=0x%04x subsys=0x%04x:0x%04x\n",
                 (pdev->class >> 16) & 0xff, (pdev->class >> 8) & 0xff,
                 pdev->vendor, pdev->device,
                 pdev->subsystem_vendor, pdev->subsystem_device);
        return -ENODEV;
    }
    error = nv_rs_pci_open(pdev, &lease);
    if (error) return error;
    nv_rs_sriov_maybe_unhide_msix(pdev);
    nv_rs_pci_save_state_no_master(pdev);
#ifdef CONFIG_PCI_IOV
    if (nv_rs_sriov_is_armed() && nv_rs_sriov_is_target_dev(pdev) && !pdev->is_physfn) {
        dev_warn(&pdev->dev,
                 "sriov_reveal: SR-IOV is uninitialized on this device (is_physfn=0); "
                 "verify hardware support and follow the approved SR-IOV bring-up procedure before enabling VFs\n");
    }
#endif
    error = nv_rs_pci_read32(lease, 0, &info.boot0);
    if (error) goto fail_lease;
    error = nv_rs_pci_read32(lease, 4, &info.boot1);
    if (error) goto fail_lease;
    error = nv_rs_pci_read32(lease, 0xa00, &info.boot42);
    if (error) goto fail_lease;
    if (info.boot0 == U32_MAX || info.boot42 == U32_MAX) {
        error = -ENODEV; goto fail_lease;
    }
    info.vendor = pdev->vendor; info.device = pdev->device;
    info.subvendor = pdev->subsystem_vendor; info.subdevice = pdev->subsystem_device;
    error = nv_rs_gpu_owner_create(lease, &info, &owner);
    if (error) goto fail_lease;
    error = nv_rs_gpu_owner_register_open(owner);
    if (error) {
        nv_rs_gpu_owner_remove(owner);
        return error;
    }
    pci_set_drvdata(pdev, owner);
    /* RM API inventory (NV_ESC_CARD_INFO, probed ids). Failure only hides the GPU there. */
    error = nv_rs_rmapi_node_gpu_add(pdev, info.boot0);
    if (error < 0)
        dev_warn(&pdev->dev, "not listed on the RM API control node (%d)\n", error);
    else {
        if (nv_rs_pci_get(lease) &&
            nv_rs_rmapi_node_gpu_reader(pdev, nv_rs_rmapi_read32, nv_rs_rmapi_release, lease))
            nv_rs_pci_put(lease);
        nv_rs_rmapi_node_gpu_runtime(pdev, owner);
    }
    if (nv_rs_hwmon_register(pdev) < 0)
        dev_warn(&pdev->dev, "failed to register /sys/class/hwmon sensor node\n");
    dev_info(&pdev->dev,
             nv_rs_runtime_engines()
                 ? "Rust PCI/DMA preparation complete; runtime engines armed for first open\n"
                 : "Rust PCI/DMA preparation complete; runtime_engines=0 (engine initialization and CUDA disabled)\n");
    return 0;
fail_lease:
    nv_rs_pci_mark_removed(lease);
    nv_rs_pci_put(lease);
    return error;
}
#ifdef CONFIG_PCI_IOV
static void nv_rs_sriov_disable_work_fn(struct work_struct *work)
{
    struct nv_rs_sriov_disable_work *dw =
        container_of(to_delayed_work(work), struct nv_rs_sriov_disable_work, dwork);
    struct pci_dev *pdev = dw->pdev;
    bool should_disable;

    /* Acquire device_lock without blocking so we never stall the workqueue or
     * ABBA-deadlock with concurrent PF removal (pci_rescan_remove_lock ->
     * device_lock). If device_lock is busy (e.g., nv_rs_remove() is still
     * unwinding inside device_release_driver() after clearing pdev->driver),
     * requeue this work item and keep dw->node on nv_rs_sriov_disabling_list
     * until we acquire device_lock and decide whether disable is needed.
     * Never hold device_lock across pci_disable_sriov()/sriov_del_vfs(). */
    if (!device_trylock(&pdev->dev)) {
        queue_delayed_work(nv_rs_sriov_wq, &dw->dwork, msecs_to_jiffies(10));
        return;
    }

    should_disable = !pdev->driver && pdev->is_physfn && pci_num_vf(pdev) > 0;
    device_unlock(&pdev->dev);

    if (should_disable) {
        if (pci_vfs_assigned(pdev)) {
            dev_warn(&pdev->dev,
                     "leaving %d assigned SR-IOV VF(s) enabled after PF unbind\n",
                     pci_num_vf(pdev));
        } else {
            pci_disable_sriov(pdev);
        }
    }

    mutex_lock(&nv_rs_sriov_guard_lock);
    list_del(&dw->node);
    mutex_unlock(&nv_rs_sriov_guard_lock);
    wake_up_all(&nv_rs_sriov_drain_wq);

    pci_dev_put(pdev);
    kfree(dw);
}
#endif

static void nv_rs_remove(struct pci_dev *pdev)
{
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    if (!owner) return;
#ifdef CONFIG_PCI_IOV
    if (pdev->is_physfn && pci_num_vf(pdev) > 0) {
        if (pci_vfs_assigned(pdev)) {
            dev_warn(&pdev->dev,
                     "removing PF with %d assigned VFs enabled; leaving assigned VFs intact\n",
                     pci_num_vf(pdev));
        } else if (nv_rs_sriov_wq) {
            /* Defer pci_disable_sriov() to nv_rs_sriov_wq while recording pdev on
             * nv_rs_sriov_disabling_list BEFORE returning so rebind cannot race
             * teardown and neither .remove() nor the worker holds device_lock
             * across pci_disable_sriov()/sriov_del_vfs(). */
            struct nv_rs_sriov_disable_work *dw = kzalloc(sizeof(*dw), GFP_KERNEL);
            if (dw) {
                INIT_DELAYED_WORK(&dw->dwork, nv_rs_sriov_disable_work_fn);
                INIT_LIST_HEAD(&dw->node);
                dw->pdev = pci_dev_get(pdev);
                mutex_lock(&nv_rs_sriov_guard_lock);
                list_add_tail(&dw->node, &nv_rs_sriov_disabling_list);
                queue_delayed_work(nv_rs_sriov_wq, &dw->dwork, 0);
                mutex_unlock(&nv_rs_sriov_guard_lock);
            } else {
                dev_warn(&pdev->dev,
                         "failed to queue deferred SR-IOV disable for %d unassigned VFs; disable via sriov_numvfs=0 after rebind\n",
                         pci_num_vf(pdev));
            }
        }
    }
#endif
    /* No engines/IRQs are active during current preparation. Future runtime
     * must quiesce them before this final driver-reference handoff. */
    nv_rs_open_trace("remove-enter");
    nv_rs_hwmon_unregister(pdev);
    nv_rs_rmapi_node_gpu_remove(pdev);
    pci_set_drvdata(pdev, NULL);
    nv_rs_gpu_owner_remove(owner);
    nv_rs_open_trace("remove-exit");
}

#ifdef CONFIG_PCI_IOV
static int nv_rs_sriov_configure(struct pci_dev *pdev, int num_vfs)
{
    int error;
    int max_vfs;

    if (num_vfs < 0)
        return -EINVAL;
    if (num_vfs == 0) {
        if (pci_vfs_assigned(pdev)) {
            dev_warn(&pdev->dev, "cannot disable SR-IOV while VFs are assigned\n");
            return -EBUSY;
        }
        pci_disable_sriov(pdev);
        return 0;
    }

    if (!pdev->is_physfn) {
        dev_err(&pdev->dev,
                "SR-IOV is uninitialized on this device (is_physfn=0); "
                "verify hardware support and follow the approved SR-IOV bring-up procedure before enabling VFs\n");
        return -ENODEV;
    }

    max_vfs = nv_rs_sriov_effective_limit(pdev);
    if (max_vfs < 0) {
        dev_err(&pdev->dev,
                "failed to verify SR-IOV capability layout/InitialVFs (%d); refusing to enable VFs\n",
                max_vfs);
        return max_vfs;
    }
    if (max_vfs > 0 && num_vfs > max_vfs) {
        dev_err(&pdev->dev,
                "requested %d VFs exceeds effective SR-IOV limit %d (ARI=%d)\n",
                num_vfs, max_vfs,
                (pdev->bus && pci_ari_enabled(pdev->bus)) ? 1 : 0);
        return -ERANGE;
    }

    error = pci_enable_sriov(pdev, num_vfs);
    if (error)
        return error;
    return pci_num_vf(pdev);
}
#endif

/* Block or release driver Bus Master enablement during PCIe AER recovery under
 * the PCI adapter mutex so an already-running worker that outlasts the stop
 * deadline cannot re-enable PCI_COMMAND_MASTER during recovery. */
static void nv_rs_pci_contain_aer_dma(struct pci_dev *pdev,
                                      struct nv_rs_gpu_owner *owner,
                                      bool blocked)
{
    struct nv_rs_pci *lease = owner ? nv_rs_gpu_owner_pci_get(owner) : NULL;
    if (lease) {
        nv_rs_pci_set_aer_dma_blocked(lease, blocked);
        nv_rs_pci_put(lease);
    } else if (blocked) {
        pci_clear_master(pdev);
    }
}

#ifdef CONFIG_PM
/* Contain PCI DMA under the PCI adapter mutex and latch PM_FLAG_RESET_REQUIRED
 * so neither ordinary admission nor an in-flight bring-up can re-enable Bus
 * Master until a verified hardware GPU reset clears both gates. When
 * keep_modeset_pending is true (system resume failed after suspend already
 * notified modeset), retain PM_FLAG_MODESET_RESUME_PENDING across
 * reset-required so verified AER recovery notifies modeset resume before
 * opening admission. */
static void nv_rs_pci_contain_reset_required_impl(struct pci_dev *pdev,
                                                  struct nv_rs_gpu_owner *owner,
                                                  void *gpu,
                                                  bool keep_modeset_pending)
{
    struct nv_rs_pci *lease = owner ? nv_rs_gpu_owner_pci_get(owner) : NULL;
    if (lease) {
        nv_rs_pci_set_reset_dma_blocked(lease, true);
        nv_rs_pci_put(lease);
    } else {
        pci_clear_master(pdev);
    }
    if (keep_modeset_pending)
        nv_rs_gpu_pm_abort_resume_reset_required(gpu);
    else
        nv_rs_gpu_pm_abort_reset_required(gpu);
}

static void nv_rs_pci_contain_reset_required(struct pci_dev *pdev,
                                             struct nv_rs_gpu_owner *owner,
                                             void *gpu)
{
    nv_rs_pci_contain_reset_required_impl(pdev, owner, gpu, false);
}

static void nv_rs_pci_contain_resume_reset_required(struct pci_dev *pdev,
                                                    struct nv_rs_gpu_owner *owner,
                                                    void *gpu)
{
    nv_rs_pci_contain_reset_required_impl(pdev, owner, gpu, true);
}

/* Faithful 580.178.04 S3/S4 & RTD3 power-management lifecycle matching
 * nvidia/nv.c (nv_pmops_*, nvidia_suspend/resume, nvidia_transition_dynamic_power)
 * and nv-kernel.o_binary (rm_power_management @ 0x6ee4bd0,
 * rm_transition_dynamic_power @ 0x6ee4ee0). */
static int nv_rs_pm_do_suspend(struct device *dev, u32 action)
{
    struct pci_dev *pdev = to_pci_dev(dev);
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    void *gpu;
    u32 gpu_id = 0;
    int decision;
    bool lost;

    if (!owner)
        return 0;
    gpu = nv_rs_gpu_owner_state(owner);
    decision = nv_rs_gpu_pm_suspend_begin(gpu, action,
                                          nv_rs_gpu_owner_runtime_active(owner), &gpu_id);
    if (decision < 0)
        return -EIO;
    if (decision == 0) {
        if (action == NV_RS_PM_ACTION_STANDBY)
            nv_rs_pci_save_state_no_master(pdev);
        return 0;
    }

    /* Notify modeset first (nv.c:4527), then quiesce runtime engines/channels. */
    nv_rs_modeset_notify_suspend(gpu_id);
    lost = nv_rs_gpu_pm_verify_alive(gpu) != 0;
    nv_rs_rmapi_revoke_runtime_userd(gpu_id, lost);
    if (!lost) {
        /* Wait for worker retirement before disabling PCI / entering D3hot:
         * modeset suspend and USERD VMA revocation have already occurred, so
         * entering D3hot with a live worker is unsafe and mid-teardown cannot
         * be rolled back without first retiring the worker. */
        int stop_err = nv_rs_gpu_owner_runtime_stop(owner);
        if (stop_err) {
            struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);
            dev_err(dev,
                    "nvidia_rs: runtime engine teardown failed during PM suspend (%d); "
                    "clearing Bus Master, keeping PCI in D0, resuming modeset, and marking GPU reset-required\n",
                    stop_err);
            /* Contain PCI DMA under p->access after the runtime worker has
             * retired, refresh saved PCI state with Bus Master cleared so a
             * later AER slot_reset cannot restore PCI_COMMAND_MASTER, then
             * undo the completed modeset suspend notification before clearing
             * PM_FLAG_SUSPENDED and latching PM_FLAG_RESET_REQUIRED. PCI stays
             * in D0 and any page-table quarantine remains latched until a
             * verified hardware reset clears it. */
            if (lease) {
                nv_rs_pci_set_reset_dma_blocked(lease, true);
                nv_rs_pci_put(lease);
            } else {
                pci_clear_master(pdev);
            }
            nv_rs_pci_save_state_no_master(pdev);
            nv_rs_modeset_notify_resume(gpu_id);
            nv_rs_gpu_pm_abort_reset_required(gpu);
            return -EIO;
        }
    } else {
        dev_warn(dev, "GPU appears lost during PM suspend; skipping engine teardown\n");
    }

    nv_rs_pci_save_state_no_master(pdev);
    pci_disable_device(pdev);
    pci_set_power_state(pdev, PCI_D3hot);
    return 0;
}

static int nv_rs_pm_do_resume(struct device *dev)
{
    struct pci_dev *pdev = to_pci_dev(dev);
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    void *gpu;
    u32 flags = 0;
    u32 gpu_id = 0;
    int decision, error;

    if (!owner)
        return 0;
    gpu = nv_rs_gpu_owner_state(owner);
    decision = nv_rs_gpu_pm_resume_begin(gpu, &flags, &gpu_id);
    if (decision < 0)
        return -EIO;
    if (decision == 0)
        return 0;

    pci_set_power_state(pdev, PCI_D0);
    pci_restore_state(pdev);
    error = pci_enable_device_mem(pdev);
    if (error) {
        dev_err(dev, "pci_enable_device_mem failed on PM resume (%d); clearing Bus Master and marking GPU reset-required\n",
                error);
        nv_rs_pci_contain_resume_reset_required(pdev, owner, gpu);
        return -EIO;
    }
    nv_rs_pci_save_state_no_master(pdev);
    {
        struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);
        error = lease ? nv_rs_pci_bus_master(lease, true) : -ENODEV;
        if (lease)
            nv_rs_pci_put(lease);
        if (error) {
            dev_err(dev, "failed to enable Bus Master on PM resume (%d); keeping Bus Master disabled and marking GPU reset-required\n",
                    error);
            nv_rs_pci_contain_resume_reset_required(pdev, owner, gpu);
            return -EIO;
        }
    }

    error = nv_rs_gpu_pm_verify_alive(gpu);
    if (error) {
        dev_err(dev, "GPU BAR0 PMC_BOOT_0 verification failed on PM resume (%d); clearing Bus Master and marking GPU reset-required\n",
                error);
        nv_rs_pci_contain_resume_reset_required(pdev, owner, gpu);
        return -EIO;
    }
    nv_rs_rmapi_runtime_userd_ready(gpu_id, true);
    if ((flags & NV_RS_PM_RESUME_RESTART_RUNTIME) && nv_rs_runtime_engines()) {
        struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);
        bool worker_started = false;
        if (lease)
            nv_rs_pci_pm_resume_enter(lease);
        error = nv_rs_gpu_owner_runtime_start_tracked(owner, &worker_started);
        if (lease) {
            nv_rs_pci_pm_resume_leave(lease);
            nv_rs_pci_put(lease);
        }
        if (error) {
            if (worker_started || !nv_rs_engine_quiescence_confirmed(gpu_id)) {
                dev_err(dev, "runtime engine bring-up failed on PM resume (%d); clearing Bus Master and marking GPU reset-required\n",
                        error);
                nv_rs_pci_contain_resume_reset_required(pdev, owner, gpu);
            } else {
                dev_err(dev, "runtime engine worker start failed on PM resume before bring-up (%d); leaving GPU retryable\n",
                        error);
                /* PCI is back in D0 and BAR0 is alive, and no worker touched
                 * hardware. Clear PM_FLAG_SUSPENDED and balance modeset resume
                 * without latching PM_FLAG_RESET_REQUIRED so later opens or
                 * suspend/resume cycles can retry cleanly. */
                nv_rs_gpu_pm_suspend_rollback(gpu);
                nv_rs_modeset_notify_resume(gpu_id);
            }
            return -EIO;
        }
    }

    nv_rs_gpu_pm_resume_finish(gpu);
    /* Notify modeset after GPU and runtime engines are restored (nv.c:4590). */
    nv_rs_modeset_notify_resume(gpu_id);
    return 0;
}

static int nv_rs_pmops_suspend(struct device *dev)
{
    /* Failed teardown in nv_rs_pm_do_suspend() already balanced modeset resume,
     * kept PCI in D0, preserved any page-table quarantine, and latched
     * PM_FLAG_RESET_REQUIRED; do not invoke ordinary nv_rs_pm_do_resume() on a
     * reset-required GPU. */
    return nv_rs_pm_do_suspend(dev, NV_RS_PM_ACTION_STANDBY) ? -EIO : 0;
}

static int nv_rs_pmops_resume(struct device *dev)
{
    return nv_rs_pm_do_resume(dev) ? -EIO : 0;
}

static int nv_rs_pmops_freeze(struct device *dev)
{
    /* Same reset-required PM outcome as nv_rs_pmops_suspend(). */
    return nv_rs_pm_do_suspend(dev, NV_RS_PM_ACTION_HIBERNATE) ? -EIO : 0;
}

static int nv_rs_pmops_thaw(struct device *dev)
{
    (void)dev;
    return 0;
}

static int nv_rs_pmops_poweroff(struct device *dev)
{
    (void)dev;
    return 0;
}

static int nv_rs_pmops_restore(struct device *dev)
{
    return nv_rs_pm_do_resume(dev) ? -EIO : 0;
}

static int nv_rs_pmops_runtime_suspend(struct device *dev)
{
    struct pci_dev *pdev = to_pci_dev(dev);
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    int decision;

    if (!owner)
        return 0;
    decision = nv_rs_gpu_pm_runtime_suspend(nv_rs_gpu_owner_state(owner),
                                            nv_rs_gpu_owner_runtime_active(owner));
    if (decision == -EAGAIN)
        return -EAGAIN;
    if (decision < 0)
        return -EIO;
    if (decision == 1) {
        int stop_err = nv_rs_gpu_owner_runtime_stop(owner);
        if (stop_err) {
            void *gpu = nv_rs_gpu_owner_state(owner);
            u32 resume_flags = 0;
            int resume_decision;

            dev_err(dev,
                    "nvidia_rs: runtime engine teardown failed during RTD3 suspend (%d)\n",
                    stop_err);
            resume_decision = nv_rs_gpu_pm_runtime_resume(gpu, &resume_flags);
            if (resume_decision == 1 &&
                (resume_flags & NV_RS_PM_RESUME_RESTART_RUNTIME) &&
                nv_rs_runtime_engines()) {
                struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);
                int start_err;

                if (lease)
                    nv_rs_pci_pm_resume_enter(lease);
                start_err = nv_rs_gpu_owner_runtime_start(owner);
                if (lease) {
                    nv_rs_pci_pm_resume_leave(lease);
                    nv_rs_pci_put(lease);
                }
                if (!start_err && !nv_rs_gpu_pm_is_reset_required(gpu)) {
                    /* Rollback cleanly restored the active runtime in D0
                     * without latching reset-required; commit runtime resume
                     * and return -EBUSY so Linux runtime PM treats this as a
                     * retryable suspend refusal rather than latching
                     * dev->power.runtime_error = -EIO. */
                    nv_rs_gpu_pm_runtime_resume_finish(gpu);
                    dev_warn(dev,
                             "nvidia_rs: RTD3 suspend teardown failed (%d) but runtime rollback succeeded; keeping GPU active in D0\n",
                             stop_err);
                    return -EBUSY;
                }
                /* Runtime teardown already failed with stop_err, so leaving
                 * rollback without an active runtime (or with reset-required)
                 * leaves hardware state unconfirmed; contain DMA and latch
                 * reset-required. */
                dev_err(dev,
                        "nvidia_rs: runtime engine restart failed during RTD3 rollback (%d); "
                        "clearing Bus Master and marking GPU reset-required\n",
                        start_err);
                nv_rs_pci_contain_reset_required(pdev, owner, gpu);
            } else {
                nv_rs_pci_contain_reset_required(pdev, owner, gpu);
            }
            return -EIO;
        }
        nv_rs_pci_save_state_no_master(pdev);
        pci_disable_device(pdev);
        pci_set_power_state(pdev, PCI_D3hot);
    }
    return 0;
}

static int nv_rs_pmops_runtime_resume(struct device *dev)
{
    struct pci_dev *pdev = to_pci_dev(dev);
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    void *gpu;
    u32 flags = 0;
    int decision, error;
    bool worker_started = false;

    if (!owner)
        return 0;
    /* Prevent RTD3 runtime resume from enabling Bus Master or touching hardware
     * during overlapping PCIe AER recovery on kernels without the AER runtime-PM
     * backport. */
    if (nv_rs_gpu_owner_is_aer_recovering(owner)) {
        dev_warn(dev,
                 "nvidia_rs: deferring RTD3 runtime resume while PCIe AER recovery is active\n");
        return -EBUSY;
    }
    gpu = nv_rs_gpu_owner_state(owner);
    decision = nv_rs_gpu_pm_runtime_resume(gpu, &flags);
    if (decision < 0)
        return -EIO;
    if (decision == 1) {
        pci_set_power_state(pdev, PCI_D0);
        pci_restore_state(pdev);
        error = pci_enable_device_mem(pdev);
        if (error) {
            dev_err(dev,
                    "pci_enable_device_mem failed on RTD3 runtime resume (%d); clearing Bus Master and marking GPU reset-required\n",
                    error);
            nv_rs_pci_contain_reset_required(pdev, owner, gpu);
            return -EIO;
        }
        nv_rs_pci_save_state_no_master(pdev);
        if (nv_rs_gpu_owner_is_aer_recovering(owner)) {
            dev_warn(dev,
                     "nvidia_rs: PCIe AER recovery became active during RTD3 runtime resume; keeping Bus Master disabled\n");
            goto aer_defer;
        }
        {
            struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);
            bool aer_blocked = false;
            bool reset_blocked = false;

            error = lease ? nv_rs_pci_bus_master(lease, true) : -ENODEV;
            if (error && lease) {
                aer_blocked = nv_rs_pci_is_aer_dma_blocked(lease);
                reset_blocked = nv_rs_pci_is_reset_dma_blocked(lease);
            }
            if (lease)
                nv_rs_pci_put(lease);
            if (error) {
                if ((nv_rs_gpu_owner_is_aer_recovering(owner) || aer_blocked) &&
                    !reset_blocked &&
                    !nv_rs_gpu_pm_is_reset_required(gpu)) {
                    dev_warn(dev,
                             "nvidia_rs: PCIe AER recovery blocked Bus Master during RTD3 runtime resume; keeping Bus Master disabled\n");
                    goto aer_defer;
                }
                dev_err(dev,
                        "failed to enable Bus Master on RTD3 runtime resume (%d); clearing Bus Master and marking GPU reset-required\n",
                        error);
                nv_rs_pci_contain_reset_required(pdev, owner, gpu);
                return -EIO;
            }
        }
        if (nv_rs_gpu_pm_verify_alive(gpu)) {
            dev_err(dev,
                    "GPU BAR0 PMC_BOOT_0 verification failed on RTD3 runtime resume; clearing Bus Master and marking GPU reset-required\n");
            nv_rs_pci_contain_reset_required(pdev, owner, gpu);
            return -EIO;
        }
        if ((flags & NV_RS_PM_RESUME_RESTART_RUNTIME) && nv_rs_runtime_engines()) {
            struct nv_rs_pci *lease = nv_rs_gpu_owner_pci_get(owner);
            u32 gpu_id = lease ? nv_rs_pci_gpu_id(lease) : U32_MAX;
            if (lease)
                nv_rs_pci_pm_resume_enter(lease);
            error = nv_rs_gpu_owner_runtime_start_tracked(owner, &worker_started);
            if (lease) {
                nv_rs_pci_pm_resume_leave(lease);
                nv_rs_pci_put(lease);
            }
            if (error) {
                if (worker_started || gpu_id == U32_MAX ||
                    !nv_rs_engine_quiescence_confirmed(gpu_id)) {
                    dev_err(dev,
                            "runtime engine bring-up failed on RTD3 runtime resume (%d); clearing Bus Master and marking GPU reset-required\n",
                            error);
                    nv_rs_pci_contain_reset_required(pdev, owner, gpu);
                    return -EIO;
                }
                if (nv_rs_gpu_owner_is_aer_recovering(owner))
                    goto aer_defer;
                /* PCI is back in D0, BAR0 is alive, and no runtime worker touched
                 * hardware. Commit runtime resume and return 0 so Linux runtime PM
                 * does not latch dev->power.runtime_error = -EIO (which would fail
                 * subsequent pm_runtime_resume_and_get() calls with -EINVAL until
                 * AER/rebind); keep PM_FLAG_RESET_REQUIRED clear so the caller or
                 * next open retries nv_rs_gpu_owner_runtime_start() cleanly. */
                nv_rs_gpu_pm_runtime_resume_finish(gpu);
                dev_warn(dev,
                         "runtime engine worker start failed on RTD3 runtime resume before bring-up (%d); PCI resumed to D0, leaving GPU retryable on next open\n",
                         error);
                return 0;
            }
        }
        if (nv_rs_gpu_owner_is_aer_recovering(owner))
            goto aer_defer;
        nv_rs_gpu_pm_runtime_resume_finish(gpu);
    }
    return 0;

aer_defer:
    /* AER slot_reset balances the reference after the worker retires. */
    nv_rs_gpu_pm_runtime_resume_abort(gpu);
    pci_clear_master(pdev);
    if (!worker_started)
        pci_disable_device(pdev);
    return -EBUSY;
}

static const struct dev_pm_ops nv_rs_pm_ops = {
    .suspend         = nv_rs_pmops_suspend,
    .resume          = nv_rs_pmops_resume,
    .freeze          = nv_rs_pmops_freeze,
    .thaw            = nv_rs_pmops_thaw,
    .poweroff        = nv_rs_pmops_poweroff,
    .restore         = nv_rs_pmops_restore,
    .runtime_suspend = nv_rs_pmops_runtime_suspend,
    .runtime_resume  = nv_rs_pmops_runtime_resume,
};

/* Serialize PCIe AER recovery checks/handoff against Linux runtime PM:
 * pm_runtime_disable() drains any in-flight RTD3 callback and prevents new
 * runtime PM callbacks from starting until pm_runtime_enable(). */
static inline void nv_rs_pci_rpm_aer_lock(struct pci_dev *pdev)
{
    pm_runtime_disable(&pdev->dev);
}

static inline void nv_rs_pci_rpm_aer_unlock(struct pci_dev *pdev)
{
    pm_runtime_enable(&pdev->dev);
}

/* Reconcile Linux runtime-PM state while pm_runtime_disable(&pdev->dev) is
 * held (after draining any in-flight RTD3 callback and preventing new ones
 * from starting) so any dev->power.runtime_error latched by a deferred/aborted
 * RTD3 runtime_resume (-EBUSY or -EIO) is cleared and subsequent
 * pm_runtime_resume_and_get() calls in nv_rs_pci_power_get() do not fail with
 * -EINVAL.
 *
 * Read nv_rs_gpu_pm_is_runtime_suspended() AFTER pm_runtime_disable() has
 * drained any concurrent runtime_resume/runtime_suspend callback so Linux
 * runtime-PM status matches both PCI power state and final Rust PmState: if
 * PCI is not in D0 or Rust still has PM_FLAG_RUNTIME_SUSPENDED set (e.g.,
 * runtime_resume bailed out with -EBUSY before calling
 * nv_rs_gpu_pm_runtime_resume()), set RPM_SUSPENDED so the next power_get
 * invokes nv_rs_pmops_runtime_resume() to transition Rust PmState cleanly.
 * Returns 0 on success or the negative errno from pm_runtime_set_*(). */
static inline bool nv_rs_pci_is_rust_runtime_suspended(const void *gpu)
{
    return gpu && nv_rs_gpu_pm_is_runtime_suspended(gpu);
}

static int nv_rs_pci_reconcile_runtime_pm_locked(struct pci_dev *pdev,
                                                 const void *gpu)
{
    bool rust_runtime_suspended = nv_rs_pci_is_rust_runtime_suspended(gpu);
    int rpm_err;

    if (pdev->current_state != PCI_D0 || rust_runtime_suspended)
        rpm_err = pm_runtime_set_suspended(&pdev->dev);
    else
        rpm_err = pm_runtime_set_active(&pdev->dev);
    if (rpm_err)
        dev_err(&pdev->dev,
                "nvidia_rs: failed to reconcile runtime-PM state after AER recovery (%d)\n",
                rpm_err);
    return rpm_err;
}
#else
static inline void nv_rs_pci_rpm_aer_lock(struct pci_dev *pdev)
{
    (void)pdev;
}

static inline void nv_rs_pci_rpm_aer_unlock(struct pci_dev *pdev)
{
    (void)pdev;
}

static inline bool nv_rs_pci_is_rust_runtime_suspended(const void *gpu)
{
    (void)gpu;
    return false;
}

static inline int nv_rs_pci_reconcile_runtime_pm_locked(struct pci_dev *pdev,
                                                        const void *gpu)
{
    (void)pdev;
    (void)gpu;
    return 0;
}
#endif /* CONFIG_PM */

/* Match stock 580.178.04 nv_pci_shutdown (nvidia/nv-pci.c:786-816): keep Bus
 * Master enabled while the bounded runtime-worker stop cleanly unloads any
 * active GSP session (which requires DMA for the unload RPC), then clear Bus
 * Master Enable once the stop completes or its deadline expires. */
static void nv_rs_shutdown(struct pci_dev *pdev)
{
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    if (owner)
        (void)nv_rs_gpu_owner_runtime_stop_bounded(owner, 10000);
    pci_clear_master(pdev);
    udelay(1);
}

static pci_ers_result_t nv_rs_aer_error_detected(struct pci_dev *pdev,
                                                 pci_channel_state_t state)
{
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    bool worker_stopped = true;
    int stop_err = 0;
    bool frozen = (state == pci_channel_io_frozen);
    dev_err(&pdev->dev, "nvidia_rs: PCIe AER error detected (state=%d)\n", state);
    /* Clear Bus Master immediately for DMA containment, then publish AER
     * recovery state before latching aer_dma_blocked under p->access so any
     * concurrent RTD3 resume whose Bus Master enable is rejected observes
     * AER recovery regardless of check order. Reassert after waiting on the
     * runtime worker as defense-in-depth. */
    pci_clear_master(pdev);
    if (owner)
        nv_rs_gpu_owner_aer_begin_error(owner, frozen);
    nv_rs_pci_contain_aer_dma(pdev, owner, true);
    if (owner) {
        worker_stopped = nv_rs_gpu_owner_runtime_stop_bounded_status(owner, 10000, &stop_err);
        if (stop_err)
            nv_rs_gpu_owner_aer_mark_stop_failed(owner);
    }
    nv_rs_pci_contain_aer_dma(pdev, owner, true);
    if (state == pci_channel_io_perm_failure)
        return PCI_ERS_RESULT_DISCONNECT;
    /* Refuse slot reset if the runtime worker did not retire before the
     * deadline so the PCI core never resets the device while the worker can
     * still issue MMIO or re-enable Bus Master. */
    if (!worker_stopped) {
        dev_err(&pdev->dev,
                "nvidia_rs: runtime worker did not retire during AER; disconnecting device\n");
        return PCI_ERS_RESULT_DISCONNECT;
    }
    if (owner && !frozen)
        nv_rs_gpu_owner_aer_arm_reset_canary(owner);
    return PCI_ERS_RESULT_NEED_RESET;
}

static pci_ers_result_t nv_rs_aer_slot_reset(struct pci_dev *pdev)
{
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    struct nv_rs_pci *lease = NULL;
    void *gpu = NULL;
    bool was_enabled;
    bool runtime_suspended;

    /* Drain any pre-AER in-flight RTD3 runtime PM callback and block new
     * runtime PM callbacks across PCI restore, quiescence/reset-required
     * checks, runtime-PM status reconciliation, config-space snapshot, and
     * Bus Master enable handoff. Holding pm_runtime_disable() across this
     * entire sequence prevents an overlapping RTD3 callback from latching
     * PM_FLAG_RESET_REQUIRED or clearing Bus Master after authorization, and
     * guarantees nv_rs_gpu_pm_is_runtime_suspended() is read post-drain. */
    nv_rs_pci_rpm_aer_lock(pdev);
    was_enabled = pci_is_enabled(pdev);
    if (owner)
        gpu = nv_rs_gpu_owner_state(owner);
    runtime_suspended = nv_rs_pci_is_rust_runtime_suspended(gpu);
    if (owner) {
        int stop_err = 0;

        if (!nv_rs_gpu_owner_runtime_stop_bounded_status(owner, 10000, &stop_err)) {
            dev_err(&pdev->dev,
                    "nvidia_rs: runtime worker still active after AER slot reset; disconnecting device\n");
            nv_rs_pci_rpm_aer_unlock(pdev);
            return PCI_ERS_RESULT_DISCONNECT;
        }
        if (stop_err)
            nv_rs_gpu_owner_aer_mark_stop_failed(owner);
    }
    /* Balance Linux's PCI enable_cnt before re-enabling memory space after a
     * slot reset: if the device was already enabled (enable_cnt == 1), drop
     * it to 0 first so pci_enable_device_mem() actually re-enables hardware
     * without leaking an extra enable reference. */
    if (was_enabled)
        pci_disable_device(pdev);
    if (pci_enable_device_mem(pdev)) {
        nv_rs_pci_contain_aer_dma(pdev, owner, true);
        nv_rs_pci_rpm_aer_unlock(pdev);
        return PCI_ERS_RESULT_DISCONNECT;
    }
    /* All driver pci_save_state() snapshots are captured via
     * nv_rs_pci_save_state_no_master() with PCI_COMMAND_MASTER == 0, so
     * pci_restore_state() restores BARs/config space without enabling Bus
     * Master. Keep aer_dma_blocked latched and Bus Master cleared under
     * p->access until quiescence or verified reset + BAR1 restore confirms
     * DMA is safe and nv_rs_aer_resume() completes. */
    pci_restore_state(pdev);
    nv_rs_pci_contain_aer_dma(pdev, owner, true);
    if (owner) {
        bool hw_reset_verified;
        u32 gpu_id;

        if (gpu && nv_rs_gpu_pm_verify_alive(gpu) != 0) {
            dev_err(&pdev->dev,
                    "nvidia_rs: GPU BAR0 PMC_BOOT_0 verification failed after AER slot reset\n");
            goto disconnect;
        }
        lease = nv_rs_gpu_owner_pci_get(owner);
        if (!lease) {
            dev_err(&pdev->dev,
                    "nvidia_rs: PCI lease unavailable after AER slot reset; disconnecting device\n");
            goto disconnect;
        }
        gpu_id = nv_rs_pci_gpu_id(lease);
        if (gpu_id == U32_MAX) {
            dev_err(&pdev->dev,
                    "nvidia_rs: PCI device identity unavailable after AER slot reset; disconnecting device\n");
            goto disconnect;
        }
        hw_reset_verified = nv_rs_gpu_owner_aer_consume_hw_reset_verified(owner, lease);
        if (hw_reset_verified) {
            int confirm_err = nv_rs_engine_confirm_pt_quiescence_after_reset(
                gpu_id, lease, true);
            if (confirm_err != 0) {
                dev_err(&pdev->dev,
                        "nvidia_rs: post-reset engine cleanup failed after AER slot reset (%d); keeping Bus Master disabled and disconnecting device\n",
                        confirm_err);
                goto disconnect;
            }
            if (gpu)
                nv_rs_gpu_pm_clear_reset_required(gpu);
            nv_rs_pci_set_reset_dma_blocked(lease, false);
            nv_rs_gpu_owner_aer_clear_stop_failed(owner);
        } else {
            bool stop_failed = nv_rs_gpu_owner_aer_stop_failed(owner);
            bool engine_quiescent = nv_rs_engine_quiescence_confirmed(gpu_id);
            bool pm_reset_req = gpu && nv_rs_gpu_pm_is_reset_required(gpu);
            if (stop_failed || !engine_quiescent || pm_reset_req) {
                dev_err(&pdev->dev,
                        "nvidia_rs: AER slot_reset completed without verified GPU hardware reset while quiescence is unconfirmed (stop_failed=%d engine_quiescent=%d pm_reset_req=%d); keeping Bus Master disabled and disconnecting device\n",
                        stop_failed ? 1 : 0,
                        engine_quiescent ? 1 : 0,
                        pm_reset_req ? 1 : 0);
                goto disconnect;
            }
            dev_warn(&pdev->dev,
                     "nvidia_rs: AER slot_reset completed without verified GPU hardware reset; runtime teardown confirmed quiescent\n");
        }
        nv_rs_pci_put(lease);
        lease = NULL;
    }
    /* Reconcile runtime-PM state, refresh saved PCI config space with
     * MASTER == 0, and enable Bus Master while pm_runtime_disable() is still
     * held so no overlapping RTD3 callback can race the handoff. Fail closed
     * if Linux refuses the runtime-PM status update so Bus Master stays
     * disabled and recovery disconnects instead of reopening admission. Keep
     * aer_dma_blocked latched until nv_rs_aer_resume() completes so no driver
     * nv_rs_pci_bus_master(..., true) can run during the AER recovery cycle. */
    if (nv_rs_pci_reconcile_runtime_pm_locked(pdev, gpu) != 0)
        goto disconnect;
    nv_rs_pci_save_state_no_master(pdev);
    if (runtime_suspended) {
        /* GPU remains RTD3-suspended (Linux RPM_SUSPENDED + Rust
         * PM_FLAG_RUNTIME_SUSPENDED): balance the temporary slot-reset
         * pci_enable_device_mem() reference and return to D3hot so the next
         * RTD3 runtime resume enters cleanly with enable_cnt == 0. */
        pci_disable_device(pdev);
        if (pci_set_power_state(pdev, PCI_D3hot)) {
            dev_err(&pdev->dev,
                    "nvidia_rs: failed to return runtime-suspended GPU to D3hot after AER\n");
            goto disconnected;
        }
    } else {
        pci_set_master(pdev);
    }
    nv_rs_pci_rpm_aer_unlock(pdev);
    return PCI_ERS_RESULT_RECOVERED;

disconnect:
    if (lease) {
        nv_rs_pci_set_aer_dma_blocked(lease, true);
        nv_rs_pci_put(lease);
    } else {
        nv_rs_pci_contain_aer_dma(pdev, owner, true);
    }
    if (!was_enabled || runtime_suspended)
        pci_disable_device(pdev);
disconnected:
    nv_rs_pci_rpm_aer_unlock(pdev);
    return PCI_ERS_RESULT_DISCONNECT;
}

static void nv_rs_aer_resume(struct pci_dev *pdev)
{
    struct nv_rs_gpu_owner *owner = pci_get_drvdata(pdev);
    if (owner) {
        void *gpu = nv_rs_gpu_owner_state(owner);
        struct nv_rs_pci *lease;
        int stop_err = 0;
        int rpm_err;
        u32 gpu_id = U32_MAX;
        bool worker_stopped;
        bool engine_quiescent = false;
        bool stop_failed;
        bool pm_reset_req;

        /* Hold pm_runtime_disable() across the final quiescence/reset-required
         * checks, runtime-PM state reconciliation, and the two-phase recovery
         * release:
         * 1) Reconcile Linux RPM_ACTIVE / RPM_SUSPENDED while RTD3 callbacks are
         *    drained and blocked, and while aer_recovering + aer_admission_blocked
         *    are both set; if Linux refuses the status update, stay fail-closed
         *    with DMA contained and both recovery gates latched.
         * 2) Clear aer_dma_blocked and aer_recovering
         *    (nv_rs_gpu_owner_aer_release_pm_gate) before pm_runtime_enable()
         *    so any subsequent RTD3 runtime_resume never bails out with -EBUSY
         *    or latches dev->power.runtime_error, while keeping
         *    aer_admission_blocked set so ordinary runtime starts and
         *    open_gpu() stay closed across the pm_runtime_disable() window.
         * 3) Re-enable Linux runtime PM (nv_rs_pci_rpm_aer_unlock).
         * 4) Complete any deferred modeset-resume notification left pending by
         *    a failed system resume across PM_FLAG_RESET_REQUIRED before opening
         *    admission.
         * 5) Clear aer_admission_blocked (nv_rs_gpu_owner_aer_finish_recovery)
         *    so ordinary runtime starts and open_gpu() always enter
         *    nv_rs_pci_power_get() with runtime PM enabled. */
        nv_rs_pci_rpm_aer_lock(pdev);
        /* Reclaim any runtime worker whose stop timed out during error_detected
         * and retired while the PCIe slot was being reset. */
        worker_stopped = nv_rs_gpu_owner_runtime_stop_bounded_status(owner, 10000, &stop_err);
        if (stop_err)
            nv_rs_gpu_owner_aer_mark_stop_failed(owner);
        lease = nv_rs_gpu_owner_pci_get(owner);
        if (lease) {
            gpu_id = nv_rs_pci_gpu_id(lease);
            if (gpu_id != U32_MAX)
                engine_quiescent = nv_rs_engine_quiescence_confirmed(gpu_id);
        }
        stop_failed = nv_rs_gpu_owner_aer_stop_failed(owner);
        pm_reset_req = gpu && nv_rs_gpu_pm_is_reset_required(gpu);
        if (!worker_stopped || stop_failed || !engine_quiescent || pm_reset_req) {
            if (lease) {
                nv_rs_pci_set_aer_dma_blocked(lease, true);
                nv_rs_pci_put(lease);
            } else {
                pci_clear_master(pdev);
            }
            nv_rs_gpu_owner_aer_restore_canary(owner);
            nv_rs_pci_rpm_aer_unlock(pdev);
            dev_err(&pdev->dev,
                    "nvidia_rs: PCIe AER resume keeping DMA contained and recovery gate latched (worker_stopped=%d stop_failed=%d engine_quiescent=%d pm_reset_req=%d)\n",
                    worker_stopped ? 1 : 0,
                    stop_failed ? 1 : 0,
                    engine_quiescent ? 1 : 0,
                    pm_reset_req ? 1 : 0);
            return;
        }
        rpm_err = nv_rs_pci_reconcile_runtime_pm_locked(pdev, gpu);
        if (rpm_err != 0) {
            if (lease) {
                nv_rs_pci_set_aer_dma_blocked(lease, true);
                nv_rs_pci_put(lease);
            } else {
                pci_clear_master(pdev);
            }
            nv_rs_gpu_owner_aer_restore_canary(owner);
            nv_rs_pci_rpm_aer_unlock(pdev);
            dev_err(&pdev->dev,
                    "nvidia_rs: PCIe AER resume keeping DMA contained and recovery gate latched after runtime-PM reconciliation failure (%d)\n",
                    rpm_err);
            return;
        }
        if (lease) {
            nv_rs_pci_set_aer_dma_blocked(lease, false);
            nv_rs_pci_put(lease);
        }
        nv_rs_gpu_owner_aer_release_pm_gate(owner);
        nv_rs_pci_rpm_aer_unlock(pdev);
        if (gpu && gpu_id != U32_MAX &&
            nv_rs_gpu_pm_take_modeset_resume_pending(gpu))
            nv_rs_modeset_notify_resume(gpu_id);
        nv_rs_gpu_owner_aer_finish_recovery(owner);
    }
    dev_info(&pdev->dev, "nvidia_rs: PCIe AER resume complete\n");
}

static const struct pci_error_handlers nv_rs_err_handlers = {
    .error_detected = nv_rs_aer_error_detected,
    .slot_reset     = nv_rs_aer_slot_reset,
    .resume         = nv_rs_aer_resume,
};

static const struct pci_device_id nv_rs_ids[] = {
    { .vendor = 0x10de, .device = PCI_ANY_ID, .subvendor = PCI_ANY_ID,
      .subdevice = PCI_ANY_ID, .class = PCI_BASE_CLASS_DISPLAY << 16,
      .class_mask = 0xff0000 },
    {0}
};
/* No MODULE_DEVICE_TABLE: do not autoload/compete for devices by product list. */
static struct pci_driver nv_rs_driver = {
    .name = "nvidia_rs", .id_table = nv_rs_ids,
    .probe = nv_rs_probe, .remove = nv_rs_remove,
#ifdef CONFIG_PCI_IOV
    .sriov_configure = nv_rs_sriov_configure,
#endif
    .shutdown = nv_rs_shutdown,
    .err_handler = &nv_rs_err_handlers,
#ifdef CONFIG_PM
    .driver.pm = &nv_rs_pm_ops,
#endif
};
int nv_rs_pci_driver_register(void)
{
    int error;
#ifdef CONFIG_PCI_IOV
    nv_rs_sriov_wq = alloc_ordered_workqueue("nv_rs_sriov", 0);
    if (!nv_rs_sriov_wq)
        return -ENOMEM;
#endif
    error = nv_rs_gpu_owner_queue_init();
    if (error) {
#ifdef CONFIG_PCI_IOV
        nv_rs_sriov_drain_and_destroy_wq();
#endif
        return error;
    }
    error = pci_register_driver(&nv_rs_driver);
    if (error) {
#ifdef CONFIG_PCI_IOV
        nv_rs_sriov_drain_and_destroy_wq();
#endif
        nv_rs_gpu_owner_queue_destroy();
        return error;
    }
    error = nv_rs_platform_driver_register();
    if (error) {
        pci_unregister_driver(&nv_rs_driver);
#ifdef CONFIG_PCI_IOV
        nv_rs_sriov_drain_and_destroy_wq();
#endif
        nv_rs_gpu_owner_queue_destroy();
    }
    return error;
}
void nv_rs_pci_driver_unregister(void)
{
    nv_rs_platform_driver_unregister();
    pci_unregister_driver(&nv_rs_driver);
#ifdef CONFIG_PCI_IOV
    nv_rs_sriov_drain_and_destroy_wq();
#endif
    /* External GPU leases pin the module. Base-only removal may queue cleanup
     * during exit; the owner queue waits for every pending timer/worker owner. */
    nv_rs_gpu_owner_queue_destroy();
}
