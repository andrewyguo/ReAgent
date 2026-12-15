"""Phi: the properties measured on every real and generated image (geometric metrics and the VLM
instrument), their bins, and the composition of a set of images in that vocabulary."""
from PIL import ImageFile as _ImageFile

# As in the paper's harness, the loop process reads truncated JPEGs instead of failing on them
# (some Objects365 images are truncated). The trainer and evaluation subprocesses do not set this,
# as the paper's did not.
_ImageFile.LOAD_TRUNCATED_IMAGES = True
