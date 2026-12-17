# Coordinate Conventions (`kinematics_core/frames/`)

All internal calculations in `ter-vd-lab` use **ISO 8855 / ROS REP-103** in SI units (`m`, `rad`, `N`, `Nm`, `kg`, `s`).

| Frame | +X | +Y | +Z | Handedness |
| --- | --- | --- | --- | --- |
| `iso_8855` (Internal) | Forward | Left | Up | Right-handed |
| `godot_local` | Right | Up | Back (`-Z` is Fwd) | Right-handed |
| `sae_j670` | Forward | Right | Down | Right-handed |
| `optimum_k` | Configurable adapter (`mm <-> m`, `deg <-> rad`, proper $R \in SO(3)$) | — | — | Right-handed |

- **Corner order:** `[FL, FR, RL, RR]`.
- **Symmetry rule:** `mirror_y` (`Y_R = -Y_L` in ISO 8855).
- **Vehicle camber sign:** negative = top of tire leans inward toward vehicle centerline.
- **Vehicle toe sign:** positive = toe-in (front of tire points inward toward centerline).
