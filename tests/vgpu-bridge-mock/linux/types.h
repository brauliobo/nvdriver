#ifndef VGPU_BRIDGE_MOCK_KERNEL_H
#define VGPU_BRIDGE_MOCK_KERNEL_H
/* Host stand-ins for the kernel APIs vgpu_bridge.c uses; no device access. */
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
#define U16_MAX UINT16_MAX
#define GFP_KERNEL 0
#define WQ_UNBOUND 0
#define THIS_MODULE NULL
#define EXPORT_SYMBOL(sym) extern int nv_rs_mock_export_##sym
#define PCI_NUM_RESET_METHODS 8
#define PCI_DEV_FLAGS_NO_FLR_RESET (1u << 10)
#define PCI_COMMAND 0x04
#define PCI_COMMAND_MASTER 0x04
#define PCI_EXT_CAP_ID_SRIOV 0x10
#define PCI_SRIOV_CTRL 0x08
#define PCI_SRIOV_CTRL_VFE 0x01
#define container_of(ptr, type, member) ((type *)((char *)(ptr) - offsetof(type, member)))
#define min(a, b) ((a) < (b) ? (a) : (b))
static inline void pr_info_ratelimited(const char *fmt, ...) { (void)fmt; }
#define pci_err(dev, ...) ((void)(dev))
#define pci_info(dev, ...) ((void)(dev))
#define pci_warn(dev, ...) ((void)(dev))

struct mutex { bool held; };
#define DEFINE_MUTEX(name) struct mutex name
void mutex_lock(struct mutex *m);
void mutex_unlock(struct mutex *m);

#define CONFIG_IOMMUFD 1
#define IS_ENABLED(option) (option)
#define KERNEL_VERSION(a, b, c) (((a) << 16) + ((b) << 8) + (c))
#define LINUX_VERSION_CODE KERNEL_VERSION(7, 3, 0)
#define MODULE_IMPORT_NS(ns) extern int nv_rs_mock_import_ns
struct iommufd_device { int unbinds; };
void iommufd_device_unbind(struct iommufd_device *idev);

struct device { void *driver; bool locked; };
struct pci_dev {
	struct device dev;
	struct pci_dev *physfn;
	u8 reset_methods[PCI_NUM_RESET_METHODS];
	u32 dev_flags;
	int refs;
	bool master, master_stuck, vfs_enabled;
	int command_read_error;
};
static inline struct pci_dev *pci_physfn(struct pci_dev *dev) { return dev->physfn; }
int pci_find_ext_capability(struct pci_dev *dev, int cap);
void device_lock(struct device *dev);
void device_unlock(struct device *dev);
struct pci_dev *pci_dev_get(struct pci_dev *pdev);
void pci_dev_put(struct pci_dev *pdev);
void pci_clear_master(struct pci_dev *pdev);
int pci_read_config_word(struct pci_dev *pdev, int where, u16 *value);

struct work_struct { int unused; };
struct workqueue_struct { int unused; };
struct delayed_work { struct work_struct work; void (*fn)(struct work_struct *); bool queued; };
#define INIT_DELAYED_WORK(dw, f) ((dw)->fn = (f), (dw)->queued = false)
static inline struct delayed_work *to_delayed_work(struct work_struct *work)
{
	return container_of(work, struct delayed_work, work);
}
struct workqueue_struct *alloc_workqueue(const char *name, unsigned int flags, int active);
void destroy_workqueue(struct workqueue_struct *wq);
bool queue_delayed_work(struct workqueue_struct *wq, struct delayed_work *dw, unsigned long delay);
static inline unsigned long msecs_to_jiffies(unsigned int ms) { return ms; }

struct list_head { struct list_head *next, *prev; };
#define LIST_HEAD(name) struct list_head name = { &(name), &(name) }
static inline void list_add(struct list_head *entry, struct list_head *head)
{
	entry->next = head->next;
	entry->prev = head;
	head->next->prev = entry;
	head->next = entry;
}
static inline void list_del(struct list_head *entry)
{
	entry->prev->next = entry->next;
	entry->next->prev = entry->prev;
}
#define list_for_each_entry(pos, head, member) \
	for (pos = container_of((head)->next, __typeof__(*pos), member); &pos->member != (head); \
	     pos = container_of(pos->member.next, __typeof__(*pos), member))
#define ERR_PTR(error) ((void *)(intptr_t)(error))
#define IS_ERR(ptr) ((uintptr_t)(ptr) >= (uintptr_t)-4095)
static inline bool list_empty(const struct list_head *head) { return head->next == head; }

void *kzalloc(size_t size, int flags);
void kfree(const void *ptr);
void *kvzalloc(size_t size, int flags);
void kvfree(const void *ptr);
void __module_get(void *module);
void module_put(void *module);
#endif
