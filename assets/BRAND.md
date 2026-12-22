# Tidal brand assets

The Tidal mark is a faceted full moon rising behind two low-poly waves: the moon pulls the
tide, the way Tidal pulls the bits an expert needs in from the SSD. The facets are lit from
the top left, like a cut stone.

| File | Use |
| --- | --- |
| `logo.svg` | Mark and wordmark, for light backgrounds (README, docs) |
| `logo-dark.svg` | Mark and wordmark, for dark backgrounds |
| `mark.svg` | The mark alone, transparent background |
| `icon.svg` | Rounded-square app and desktop icon |
| `icon-round.svg` | Round icon for avatars that crop to a circle |
| `icon-512.png` | 512 px round icon, for the GitHub organization or user avatar |
| `social-preview.svg`, `social-preview.png` | 1280 × 640 image for GitHub's social preview (Settings › General › Social preview) |

All SVGs are plain shapes with no fonts, images or scripts. The wordmark is lowercase "tidal"
from Inter Display Bold (SIL Open Font License), converted to outlines.

## Colours

| Name | Hex |
| --- | --- |
| Deep water (background) | `#0A2540` |
| Moon gold (mid / light / shadow) | `#F2C14E` / `#FCEBC2` / `#C98A2B` |
| Tide teal (mid / light / shadow) | `#13A8B5` / `#8BE6DF` / `#0B5E73` |
| Foam | `#A8EEE8` |
| Wordmark on dark | `#E8F4F6` |

## How it was made

Drawn as code (Python generating SVG), not with an image model. The brief: an original,
tide-themed mark that works as a GitHub avatar, an app icon and a desktop icon, in light and
dark, legible at 16 px, with faceted gem-like shading in the spirit of Obsidian's logo but no
shared shapes. It came from four rounds of options; this is round 4, option 5,
"Crystal moonrise".
