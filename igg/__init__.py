"""IndustryGuard Gen+ — controlled industrial defect synthesis by DDPM inpainting.

Modules
-------
data        MVTec AD discovery, frozen train/val split, patches, real test set
procedural  procedural masks (thin lines, blobs) and defect operators (protocol P)
unet        U-Net used by both the DDPM (7-channel input + timestep) and the segmenter
diffusion   cosine noise schedule, losses A / B / C, DDIM sampler
train_ddpm  training entry point (one configuration per run)
quality     generative quality metrics (off-mask error, adherence, LPIPS, memorisation)
segment     lightweight segmenter, utility conditions, AUROC / IoU / bootstrap
"""

CATEGORIES = ("leather", "tile")
PATCH = 64
IMG = 256
