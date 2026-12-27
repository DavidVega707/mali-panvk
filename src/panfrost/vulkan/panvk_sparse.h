/*
 * Copyright © 2026 PanVK kbase-android contributors
 * SPDX-License-Identifier: MIT
 *
 * Sparse resources on kbase, see kmod/kbase_sparse.h for the mappings.
 *
 * - Loads and samples use the address of the resource. Stores use
 *   kbase_sparse_store_va() of it. Shaders do that themselves, for the address
 *   of every global store (lower_sparse_stores()), if the device enables
 *   sparse residency. Attachments have pan_image_plane::store_offset_B, and
 *   commands that write without an application or meta shader convert the
 *   address.
 * - Residency feedback and atomics whose result is used probe the RESIDENT
 *   view, which reads zero where the resource is bound. Whatever touches no
 *   memory (null descriptors, texels out of bounds, a zero border color) reads
 *   zero too and counts as resident.
 *   An image view has an extra texture descriptor for the probe in a table of
 *   the device. Its index is in the upper 16 bits of the last word of the
 *   texture descriptor, which the hardware does not use, and the shader reads
 *   it from there. v6/v7 reach the table with direct indexing (jm-v7 050). Accesses that have an exact address are probed at that
 *   address.
 */

#ifndef PANVK_SPARSE_H
#define PANVK_SPARSE_H

#include <stdint.h>
#include <vulkan/vulkan_core.h>

#include "kmod/kbase_sparse.h"
#include "util/rwlock.h"
#include "util/simple_mtx.h"
#include "util/u_idalloc.h"

struct panvk_device;
struct panvk_device_memory;
struct panvk_image;
struct panvk_priv_bo;

/* Entry of the shader resource tables (v9+) that holds the probe descriptors, after
 * the driver set and the user sets. The first descriptor is a null descriptor:
 * index 0 is a view that cannot be sparse.
 * shortcut: 16384 views of sparse images, grow the table if more are needed. */
#define PANVK_SPARSE_RES_TABLE 8
#define PANVK_SPARSE_PROBE_COUNT 16384

struct panvk_sparse_ctx {
   simple_mtx_t lock;
   struct panvk_priv_bo *bo; /* tiles and probe table, created on first use */
   struct util_idalloc probe_ids;

   /* Taken shared to hand work to a GPU queue, exclusively to change a range
    * that needs an idle GPU. */
   struct u_rwlock gate;
   /* Wait for everything the GPU queues were given. NULL: not possible. */
   VkResult (*wait_gpu_idle)(struct panvk_device *dev);
};

struct panvk_sparse_range {
   struct kbase_sparse_range kbase;
};

void panvk_sparse_ctx_init(struct panvk_device *dev);
void panvk_sparse_ctx_finish(struct panvk_device *dev);

/* unit_B: see kbase_sparse_range_info. residency: unbound units are allowed to
 * be accessed. */
VkResult panvk_sparse_range_create(struct panvk_device *dev, uint64_t size,
                                   uint32_t unit_B, bool residency,
                                   struct panvk_sparse_range **out);
void panvk_sparse_range_destroy(struct panvk_device *dev,
                                struct panvk_sparse_range *range);

/* Record one bind, and map everything recorded. Both return 0 or -errno; after
 * an error of the second one the device is lost. */
int panvk_sparse_range_bind(struct panvk_sparse_range *range,
                            const VkSparseMemoryBind *bind);
int panvk_sparse_range_flush(struct panvk_device *dev,
                             struct panvk_sparse_range *range);

/* Bind the decoded texels (bc_shadow) of the raw blocks a bind of a bc_sparse
 * image covers. They belong to the memory tile, not to the image: images with
 * the same format share them, and they outlive a rebind. Map them with
 * panvk_sparse_range_flush() on the range of the shadow.
 * Blocks written through a buffer or another format on the same memory are not
 * decoded. D3D12 does not ask for it ("Memory Aliasing and Data Inheritance"):
 * "After a resource is accessed, any resources which share physical memory with
 * that resource become invalidated, unless data inheritance is allowed to
 * occur. Reads of invalidated resources result in undefined resource contents."
 * Buffers and textures inherit from each other only "when the GPU supports
 * standard swizzle", which vkd3d-proton reports as unsupported. */
int panvk_sparse_bind_bc(struct panvk_device *dev, struct panvk_image *image,
                         const VkSparseMemoryBind *bind);

/* Free the decoded texels of a memory object. */
void panvk_sparse_free_bc(struct panvk_device *dev,
                          struct panvk_device_memory *mem);

/* Whether the shaders of a device convert the addresses of their stores. */
#define panvk_sparse_redirects_stores(phys_dev, features)                      \
   ((phys_dev)->kbase_sparse && ((features)->sparseResidencyBuffer ||          \
                                 (features)->sparseResidencyImage2D ||         \
                                 (features)->sparseResidencyImage3D))

/* GPU address of the probe table, 0 on failure. */
uint64_t panvk_sparse_probe_table(struct panvk_device *dev);

/* Copy a texture descriptor of a RESIDENT view into the table. Returns its
 * index, 0 on failure. */
uint32_t panvk_sparse_probe_add(struct panvk_device *dev, const void *desc);
void panvk_sparse_probe_remove(struct panvk_device *dev, uint32_t index);

#endif /* PANVK_SPARSE_H */
