// SPDX-License-Identifier: MIT
/*
 * GA10x Hardware SR-IOV Reveal via ftrace IPMODIFY (no CONFIG_LIVEPATCH needed).
 *
 * On GA106 (e.g. RTX 3060 10de:2504), hardware implements a full PCIe SR-IOV
 * Extended Capability at 0xbcc and ARI at 0xc14, but ReBAR at 0xbb0 sets
 * Next=0xc1c, skipping both capabilities in the standard capability walk.
 * When `sriov_bdfs` is non-empty, we hook pci_find_ext_capability,
 * pci_read_config_word, and pci_write_config_word via ftrace IPMODIFY to
 * reveal 0xbcc and cap exposed VFs to 4 when the upstream bridge lacks ARIFwd.
 */
#include <linux/module.h>
#include <linux/moduleparam.h>
#include <linux/pci.h>
#include <linux/string.h>
#include <linux/kernel.h>
#include <linux/ftrace.h>
#if defined(CONFIG_X86_64)
#include <asm/ibt.h>
#endif
#include "sriov_reveal.h"

#ifndef ENDBR_INSN_SIZE
#ifdef CONFIG_X86_KERNEL_IBT
#define ENDBR_INSN_SIZE 4
#else
#define ENDBR_INSN_SIZE 0
#endif
#endif

static char *sriov_bdfs = "";
module_param(sriov_bdfs, charp, 0444);
MODULE_PARM_DESC(sriov_bdfs,
		 "Comma-separated PCI BDF list (or 'auto') for GA10x SR-IOV ftrace reveal; empty disables hooks");

static unsigned int sriov_vfs = NV_RS_GA10X_NON_ARI_MAX_VFS;
module_param(sriov_vfs, uint, 0444);
MODULE_PARM_DESC(sriov_vfs,
		 "Max exposed SR-IOV VFs (1..16, auto-clamped to 4 when upstream bridge lacks ARI forwarding)");

static bool sriov_unhide_msix;
module_param(sriov_unhide_msix, bool, 0444);
MODULE_PARM_DESC(sriov_unhide_msix,
		 "Clear config dword 0x41c bit 29 (NV_XVE_PRIV_MISC_1_CYA_HIDE_MSIX_CAP) on matched GA10x PF");

static bool sriov_reveal_armed;
static int nv_rs_sriov_armed_set(const char *val, const struct kernel_param *kp)
{
	(void)val;
	(void)kp;
	return -EPERM;
}
module_param_call(sriov_reveal_armed, nv_rs_sriov_armed_set, param_get_bool, &sriov_reveal_armed, 0444);
MODULE_PARM_DESC(sriov_reveal_armed,
		 "Read-only status: Y when GA10x SR-IOV ftrace reveal hooks are armed");

static notrace bool nv_rs_sriov_matches_dev(const struct pci_dev *dev)
{
	const char *bdf;
	size_t bdf_len;
	const char *p;

	if (!dev || !dev->bus || dev->is_virtfn)
		return false;
	if (dev->vendor != PCI_VENDOR_ID_NVIDIA)
		return false;
	if ((dev->class >> 16) != PCI_BASE_CLASS_DISPLAY)
		return false;
	if (!sriov_bdfs || !sriov_bdfs[0])
		return false;
	if (strcmp(sriov_bdfs, "auto") == 0 || strcmp(sriov_bdfs, "*") == 0)
		return true;

	bdf = pci_name(dev);
	if (!bdf)
		return false;
	bdf_len = strlen(bdf);
	p = sriov_bdfs;
	while (*p) {
		const char *comma = strchr(p, ',');
		size_t tok_len = comma ? (size_t)(comma - p) : strlen(p);

		if ((tok_len == 4 && strncmp(p, "auto", 4) == 0) ||
		    (tok_len == 1 && p[0] == '*') ||
		    (tok_len == bdf_len && strncmp(p, bdf, bdf_len) == 0))
			return true;
		if (!comma)
			break;
		p = comma + 1;
	}
	return false;
}

bool nv_rs_sriov_is_target_dev(const struct pci_dev *pdev)
{
	return nv_rs_sriov_matches_dev(pdev);
}

void nv_rs_sriov_maybe_unhide_msix(struct pci_dev *pdev)
{
	u32 before = 0;
	u32 after = 0;
	int err;

	if (!sriov_unhide_msix || !nv_rs_sriov_matches_dev(pdev))
		return;

	err = pci_read_config_dword(pdev, NV_RS_GA10X_PRIV_MISC_1_OFF, &before);
	if (err != PCIBIOS_SUCCESSFUL || before == U32_MAX) {
		dev_warn(&pdev->dev,
			 "sriov_reveal: failed to read 0x%03x (err=%d val=0x%08x)\n",
			 NV_RS_GA10X_PRIV_MISC_1_OFF, err, before);
		return;
	}

	if (!(before & NV_RS_GA10X_HIDE_MSIX_CAP_BIT)) {
		dev_info(&pdev->dev,
			 "sriov_reveal: 0x%03x bit 29 (CYA_HIDE_MSIX_CAP) already clear (0x%08x)\n",
			 NV_RS_GA10X_PRIV_MISC_1_OFF, before);
		return;
	}

	err = pci_write_config_dword(pdev, NV_RS_GA10X_PRIV_MISC_1_OFF,
				     before & ~NV_RS_GA10X_HIDE_MSIX_CAP_BIT);
	if (err != PCIBIOS_SUCCESSFUL) {
		dev_warn(&pdev->dev,
			 "sriov_reveal: failed to write 0x%03x (err=%d)\n",
			 NV_RS_GA10X_PRIV_MISC_1_OFF, err);
		return;
	}

	err = pci_read_config_dword(pdev, NV_RS_GA10X_PRIV_MISC_1_OFF, &after);
	dev_info(&pdev->dev,
		 "sriov_reveal: cleared 0x%03x bit 29 (CYA_HIDE_MSIX_CAP): before=0x%08x after=0x%08x (err=%d; PCI rescan needed for Linux msix_cap refresh)\n",
		 NV_RS_GA10X_PRIV_MISC_1_OFF, before, after, err);
}

#if defined(CONFIG_PCI_IOV) && defined(CONFIG_DYNAMIC_FTRACE_WITH_REGS) && defined(CONFIG_X86_64)

static notrace unsigned int nv_rs_sriov_clamped_param_vfs(void)
{
	unsigned int vfs = sriov_vfs;

	if (vfs < 1U)
		return 1U;
	if (vfs > NV_RS_GA10X_MAX_VFS)
		return NV_RS_GA10X_MAX_VFS;
	return vfs;
}

static notrace u16 nv_rs_sriov_effective_max_vfs(const struct pci_dev *dev)
{
	unsigned int vfs = nv_rs_sriov_clamped_param_vfs();

	if (!dev || !dev->bus || !pci_ari_enabled(dev->bus)) {
		if (vfs > NV_RS_GA10X_NON_ARI_MAX_VFS)
			vfs = NV_RS_GA10X_NON_ARI_MAX_VFS;
	}

	return (u16)vfs;
}

/*
 * Replacement for pci_find_ext_capability().
 * Must NOT call pci_find_ext_capability(), pci_read_config_word(), or
 * pci_write_config_word() to guarantee zero ftrace recursion.
 */
static notrace u16 nv_rs_pci_find_ext_capability(struct pci_dev *dev, int cap)
{
	u16 pos;
	u32 hdr = 0;

	if (!dev)
		return 0;

	pos = pci_find_next_ext_capability(dev, 0, cap);
	if (pos != 0)
		return pos;

	if (cap == PCI_EXT_CAP_ID_SRIOV &&
	    nv_rs_sriov_matches_dev(dev) &&
	    !pci_dev_is_disconnected(dev)) {
		if (pci_bus_read_config_dword(dev->bus, dev->devfn,
					      NV_RS_GA10X_SRIOV_CAP_OFF,
					      &hdr) == PCIBIOS_SUCCESSFUL &&
		    hdr != U32_MAX &&
		    PCI_EXT_CAP_ID(hdr) == PCI_EXT_CAP_ID_SRIOV) {
			return NV_RS_GA10X_SRIOV_CAP_OFF;
		}
	}

	return 0;
}

/*
 * Replacement for pci_read_config_word().
 * Clamps hidden SR-IOV InitialVFs and TotalVFs to effective_max_vfs(dev).
 */
static notrace int nv_rs_pci_read_config_word(const struct pci_dev *dev,
					      int where, u16 *val)
{
	int ret;

	if (!dev || !dev->bus || !val)
		return PCIBIOS_BAD_REGISTER_NUMBER;
	if (pci_dev_is_disconnected(dev)) {
		*val = (u16)~0U;
		return PCIBIOS_DEVICE_NOT_FOUND;
	}

	ret = pci_bus_read_config_word(dev->bus, dev->devfn, where, val);
	if (ret == PCIBIOS_SUCCESSFUL &&
	    nv_rs_sriov_matches_dev(dev) &&
	    (where == NV_RS_GA10X_SRIOV_CAP_OFF + PCI_SRIOV_INITIAL_VF ||
	     where == NV_RS_GA10X_SRIOV_CAP_OFF + PCI_SRIOV_TOTAL_VF)) {
		u16 max_vfs = nv_rs_sriov_effective_max_vfs(dev);

		if (*val > max_vfs)
			*val = max_vfs;
	}

	return ret;
}

/*
 * Replacement for pci_write_config_word().
 * Clamps SR-IOV NumVFs writes to effective_max_vfs(dev).
 */
static notrace int nv_rs_pci_write_config_word(const struct pci_dev *dev,
					       int where, u16 val)
{
	if (!dev || !dev->bus)
		return PCIBIOS_BAD_REGISTER_NUMBER;
	if (pci_dev_is_disconnected(dev))
		return PCIBIOS_DEVICE_NOT_FOUND;

	if (nv_rs_sriov_matches_dev(dev) &&
	    where == NV_RS_GA10X_SRIOV_CAP_OFF + PCI_SRIOV_NUM_VF) {
		u16 max_vfs = nv_rs_sriov_effective_max_vfs(dev);

		if (val > max_vfs)
			val = max_vfs;
	}

	return pci_bus_write_config_word(dev->bus, dev->devfn, where, val);
}

static void notrace nv_rs_ftrace_find_ext_cap_cb(unsigned long ip,
						 unsigned long parent_ip,
						 struct ftrace_ops *op,
						 struct ftrace_regs *fregs)
{
	(void)ip;
	(void)parent_ip;
	(void)op;

	if (!fregs || !ftrace_regs_has_args(fregs))
		return;
	ftrace_regs_set_instruction_pointer(fregs,
					    (unsigned long)nv_rs_pci_find_ext_capability);
}

static void notrace nv_rs_ftrace_read_word_cb(unsigned long ip,
					      unsigned long parent_ip,
					      struct ftrace_ops *op,
					      struct ftrace_regs *fregs)
{
	(void)ip;
	(void)parent_ip;
	(void)op;

	if (!fregs || !ftrace_regs_has_args(fregs))
		return;
	ftrace_regs_set_instruction_pointer(fregs,
					    (unsigned long)nv_rs_pci_read_config_word);
}

static void notrace nv_rs_ftrace_write_word_cb(unsigned long ip,
					       unsigned long parent_ip,
					       struct ftrace_ops *op,
					       struct ftrace_regs *fregs)
{
	(void)ip;
	(void)parent_ip;
	(void)op;

	if (!fregs || !ftrace_regs_has_args(fregs))
		return;
	ftrace_regs_set_instruction_pointer(fregs,
					    (unsigned long)nv_rs_pci_write_config_word);
}

struct nv_rs_sriov_hook {
	const char *name;
	const void *target;
	struct ftrace_ops ops;
	bool filter_set;
	bool registered;
};

#define NV_RS_FTRACE_FLAGS \
	(FTRACE_OPS_FL_SAVE_REGS | FTRACE_OPS_FL_IPMODIFY | FTRACE_OPS_FL_RECURSION)

static struct nv_rs_sriov_hook nv_rs_sriov_hooks[] = {
	{
		.name = "pci_find_ext_capability",
		.target = pci_find_ext_capability,
		.ops = {
			.func = nv_rs_ftrace_find_ext_cap_cb,
			.flags = NV_RS_FTRACE_FLAGS,
		},
	},
	{
		.name = "pci_read_config_word",
		.target = pci_read_config_word,
		.ops = {
			.func = nv_rs_ftrace_read_word_cb,
			.flags = NV_RS_FTRACE_FLAGS,
		},
	},
	{
		.name = "pci_write_config_word",
		.target = pci_write_config_word,
		.ops = {
			.func = nv_rs_ftrace_write_word_cb,
			.flags = NV_RS_FTRACE_FLAGS,
		},
	},
};

static void nv_rs_sriov_disarm_hooks(void)
{
	int i;
	bool any = false;

	for (i = (int)ARRAY_SIZE(nv_rs_sriov_hooks) - 1; i >= 0; i--) {
		struct nv_rs_sriov_hook *h = &nv_rs_sriov_hooks[i];

		if (h->registered) {
			unregister_ftrace_function(&h->ops);
			h->registered = false;
			any = true;
		}
		if (h->filter_set) {
			ftrace_free_filter(&h->ops);
			h->filter_set = false;
		}
	}

	sriov_reveal_armed = false;
	if (any)
		pr_info("nvidia_rs: sriov_reveal disarmed\n");
}

int nv_rs_sriov_reveal_init(void)
{
	size_t i;
	int err;

	if (!sriov_bdfs || !sriov_bdfs[0]) {
		sriov_reveal_armed = false;
		return 0;
	}

	for (i = 0; i < ARRAY_SIZE(nv_rs_sriov_hooks); i++) {
		struct nv_rs_sriov_hook *h = &nv_rs_sriov_hooks[i];
		unsigned long ip = (unsigned long)h->target + ENDBR_INSN_SIZE;

		err = ftrace_set_filter_ip(&h->ops, ip, 0, 0);
		if (err) {
			pr_err("nvidia_rs: sriov_reveal ftrace_set_filter_ip(%s @ %px + %u) failed: %d\n",
			       h->name, h->target, ENDBR_INSN_SIZE, err);
			goto rollback;
		}
		h->filter_set = true;

		err = register_ftrace_function(&h->ops);
		if (err) {
			pr_err("nvidia_rs: sriov_reveal register_ftrace_function(%s) failed: %d\n",
			       h->name, err);
			goto rollback;
		}
		h->registered = true;
	}

	sriov_reveal_armed = true;
	pr_info("nvidia_rs: sriov_reveal armed for bdfs='%s' max_vfs=%u unhide_msix=%d (endbr_off=%u)\n",
		sriov_bdfs, nv_rs_sriov_clamped_param_vfs(),
		sriov_unhide_msix ? 1 : 0, ENDBR_INSN_SIZE);
	return 0;

rollback:
	nv_rs_sriov_disarm_hooks();
	return err;
}

void nv_rs_sriov_reveal_exit(void)
{
	nv_rs_sriov_disarm_hooks();
}

#else /* !(CONFIG_PCI_IOV && CONFIG_DYNAMIC_FTRACE_WITH_REGS && CONFIG_X86_64) */

int nv_rs_sriov_reveal_init(void)
{
	sriov_reveal_armed = false;
	if (sriov_bdfs && sriov_bdfs[0]) {
		pr_warn("nvidia_rs: sriov_reveal requested for bdfs='%s' but kernel lacks PCI_IOV/DYNAMIC_FTRACE_WITH_REGS/X86_64\n",
			sriov_bdfs);
		return -EOPNOTSUPP;
	}
	return 0;
}

void nv_rs_sriov_reveal_exit(void)
{
	sriov_reveal_armed = false;
}

#endif
