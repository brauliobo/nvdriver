// SPDX-License-Identifier: GPL-2.0-only
/* Standalone KUnit module. Build with CONFIG_KUNIT and CONFIG_VFIO_PCI_CORE. */
#include <kunit/test.h>
#include "../../kernel-open/vfio_vgpu/nvidia_rs_vfio_pci.c"

#define GENERATION "01234567-89ab-cdef-0123-456789abcdef"
#define PROFILE "4096 256 64 " GENERATION "\n"

static void vfio_profile_test(struct kunit *test)
{
	static const char * const invalid[] = {
		"1 2 64", "1 2 64 " GENERATION " extra",
		"x 2 64 " GENERATION, "1 -2 64 " GENERATION,
		"1 2 4294967296 " GENERATION,
		"1 2 64 " GENERATION "x",
		"1 2 64 01234567-89ab-cdef-0123-456789abcdeg",
		"1 2 64 00000000-0000-0000-0000-000000000000",
		"1 3 64 " GENERATION, "1 512 64 " GENERATION,
		"1 2 63 " GENERATION,
	};
	struct nv_rs_vfio_vdev *vdev = kunit_kzalloc(test, sizeof(*vdev), GFP_KERNEL);
	struct pci_dev *pci = kunit_kzalloc(test, sizeof(*pci), GFP_KERNEL);
	char *buf = kunit_kzalloc(test, PAGE_SIZE, GFP_KERNEL);
	struct device_attribute *profile = &dev_attr_vgpu_profile;
	struct device_attribute *active = &dev_attr_vgpu_active_profile;
	unsigned int i;

	KUNIT_ASSERT_NOT_NULL(test, vdev);
	KUNIT_ASSERT_NOT_NULL(test, pci);
	KUNIT_ASSERT_NOT_NULL(test, buf);
	mutex_init(&vdev->lock);
	pci->resource[1].end = (256 << 20) - 1;
	KUNIT_EXPECT_EQ(test, profile->show(&pci->dev, profile, buf), -ENODEV);
	KUNIT_EXPECT_EQ(test, active->show(&pci->dev, active, buf), -ENODEV);
	dev_set_drvdata(&pci->dev, vdev);
	KUNIT_ASSERT_EQ(test, profile->store(&pci->dev, profile, PROFILE, strlen(PROFILE)),
			(ssize_t)strlen(PROFILE));
	for (i = 0; i < ARRAY_SIZE(invalid); i++)
		KUNIT_EXPECT_EQ_MSG(test, profile->store(&pci->dev, profile, invalid[i],
						       strlen(invalid[i])), -EINVAL, "%s", invalid[i]);

	vdev->vf = (struct nv_rs_vgpu *)vdev;
	KUNIT_EXPECT_EQ(test, active->show(&pci->dev, active, buf), -ENODEV);
	vdev->active.vram_bytes = 1;
	vdev->vf = NULL;
	KUNIT_EXPECT_EQ(test, active->show(&pci->dev, active, buf), -ENODEV);
	KUNIT_EXPECT_EQ(test, profile->store(&pci->dev, profile, "0 0 0 " GENERATION,
					    strlen("0 0 0 " GENERATION)), -EBUSY);
	KUNIT_EXPECT_EQ(test, profile->show(&pci->dev, profile, buf), (ssize_t)strlen(PROFILE));
	KUNIT_EXPECT_STREQ(test, buf, PROFILE);
	vdev->active_profile = vdev->profile_mb;
	vdev->active_profile.vram = 2048;
	vdev->vf = (struct nv_rs_vgpu *)vdev;
	KUNIT_EXPECT_EQ(test, active->show(&pci->dev, active, buf), (ssize_t)strlen(PROFILE));
	KUNIT_EXPECT_STREQ(test, buf, "2048 256 64 " GENERATION "\n");
}

static struct kunit_case vfio_profile_cases[] = {
	KUNIT_CASE(vfio_profile_test),
	{}
};

static struct kunit_suite vfio_profile_suite = {
	.name = "nv-rs-vfio-profile",
	.test_cases = vfio_profile_cases,
};
kunit_test_suite(vfio_profile_suite);
MODULE_LICENSE("GPL");
