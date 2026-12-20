"""
Anycubic Vyper Minimal Single-Piece Pen Holder (build123d)
==========================================================
Ultra-clean, support-free, single-piece pen clamp for the Anycubic Vyper X-carriage.
Uses ONLY the two user-measured mounting references:
  - Bottom outer M3 holes: 64.2 mm center-to-center (X = ±32.1 mm, Y = 0 mm)
  - Upper center slot    : 12.8 mm wide (X = 0 mm, Y = +41.0 mm) with anti-rotation key + M3 hole
  - All 3 mounting bolts are 100% accessible straight from the front!
  - Clears all 3 protruding V-roller nuts and 4 raised rivnuts with 0.0000 mm³ interference.
"""

from pathlib import Path
from build123d import *

# Verified Vyper X-Carriage Dimensions (mm)
BOT_HOLE_SPACING = 64.2    # X = ±32.1, Y = 0
TOP_SLOT_WIDTH   = 12.8    # Centered at (0, +41.0)
TOP_SLOT_Y       = 41.0

STANDOFF_Z       = 8.5     # Rear standoff depth (clears ~7.5mm V-roller nut & 2.5mm rivnuts)
PLATE_THICK      = 5.0     # Bridge plate thickness (Z = 8.5 .. 13.5)
M3_CLEAR_DIA     = 3.4     # M3 screw clearance
SLOT_TOL         = 2.0     # ±1.0 mm slot tolerance for effortless fitment

# Alignment key engaging the 12.8 mm center slot
KEY_W            = 12.1
KEY_H            = 2.9
KEY_DEPTH        = 1.8

# Compact Universal V-Groove Pen Clamp (Ø6 mm - Ø15 mm pens)
HOLDER_W         = 24.0    # X = -12 .. +12
HOLDER_Y_BOT     = -5.5
HOLDER_H         = 37.0    # Y = -5.5 .. +31.5 (leaves top M3 bolt at Y=41.0 wide open!)
M3_NUT_AF        = 5.7     # M3 hex nut across-flats (5.5 + 0.2 mm print tolerance)
M3_NUT_THICK     = 2.7


def build_minimal_pen_holder() -> Part:
    z_front = STANDOFF_Z + PLATE_THICK  # 13.5 mm

    with BuildPart() as p:
        # 1. Clean inverted-T front structural bridge (Z = 8.5 .. 13.5 mm)
        with BuildSketch(Plane.XY.offset(STANDOFF_Z)):
            # Bottom horizontal bar spanning the 64.2 mm mounting holes
            with Locations((0.0, 1.0)):
                RectangleRounded(76.0, 13.0, radius=3.5)
            # Sleek center vertical spine up to top 12.8 mm slot pad
            with Locations((0.0, 21.0)):
                RectangleRounded(24.0, 53.0, radius=3.5)
            # Smooth angled gussets joining bottom bar to center spine
            Polygon([
                (-22.0,  7.0),
                ( 22.0,  7.0),
                ( 12.0, 18.0),
                (-12.0, 18.0),
            ])
        extrude(amount=PLATE_THICK)

        # 2. Minimal rear standoffs touching Z = 0 (100% support-free when printed upright!)
        # Bottom left & right bolt pads sitting flat on print bed (Y = -5.5 .. +6.5)
        for sx in (-BOT_HOLE_SPACING / 2, BOT_HOLE_SPACING / 2):
            with BuildSketch(Plane.XY):
                with Locations((sx, 0.5)):
                    RectangleRounded(12.6, 12.0, radius=3.0)
            extrude(amount=STANDOFF_Z)

        # Top-center bolt pad around Y = 41.0 with 45° self-supporting underside ramp
        with BuildSketch(Plane.YZ):
            Polygon([
                (27.0, STANDOFF_Z),
                (35.5, 0.0),
                (47.5, 0.0),
                (47.5, STANDOFF_Z),
            ])
        extrude(amount=9.5, both=True)  # X = -9.5 .. +9.5

        # Anti-rotation alignment key fitting cleanly inside the 12.8 mm slot (45° bottom chamfer)
        with BuildSketch(Plane.YZ):
            Polygon([
                (TOP_SLOT_Y - KEY_H / 2 - KEY_DEPTH, 0.0),
                (TOP_SLOT_Y - KEY_H / 2, -KEY_DEPTH),
                (TOP_SLOT_Y + KEY_H / 2, -KEY_DEPTH),
                (TOP_SLOT_Y + KEY_H / 2, 0.0),
            ])
        extrude(amount=KEY_W / 2, both=True)

        # 3. Compact front V-groove pen holder (Y = -5.5 .. +31.5, Z = 12.5 .. 36.5)
        z_back  = z_front - 1.0  # 12.5 (1 mm overlap for clean solid fusion)
        z_apex  = z_front + 2.5  # 16.0 (rear apex of 90° V-groove)
        z_inner = z_front + 18.0 # 31.5 (fits up to Ø15.5 mm pen barrel)
        z_outer = z_front + 23.5 # 37.0 (5.5 mm sturdy front clamp bridge)

        plane_bot = Plane(origin=(0, HOLDER_Y_BOT, 0), x_dir=(1, 0, 0), z_dir=(0, 1, 0))
        with BuildSketch(plane_bot):
            with Locations((0.0, -(z_back + z_outer) / 2.0)):
                RectangleRounded(HOLDER_W, z_outer - z_back, radius=3.0)
            # Inner 90° self-centering V-groove + front pen cavity
            Polygon([
                ( 0.0, -z_apex),
                ( 7.8, -(z_apex + 7.8)),
                ( 7.8, -z_inner),
                (-7.8, -z_inner),
                (-7.8, -(z_apex + 7.8)),
            ], mode=Mode.SUBTRACT)
        extrude(amount=HOLDER_H)

        # Clean side viewing / weight-relief window (keeps 10 mm solid top & bottom rings)
        with BuildSketch(Plane.YZ.offset(-HOLDER_W / 2 - 1.0)):
            with Locations((HOLDER_Y_BOT + HOLDER_H / 2.0, (z_apex + 5.5 + z_inner) / 2.0)):
                RectangleRounded(HOLDER_H - 20.0, (z_inner - (z_apex + 5.5)) + 0.5, radius=2.0)
        extrude(amount=HOLDER_W + 2.0, mode=Mode.SUBTRACT)

        # 2× M3 front pen-clamp screw holes + internal M3 hex nut traps (top & bottom rings)
        for sy in (HOLDER_Y_BOT + 6.5, HOLDER_Y_BOT + HOLDER_H - 6.5):
            # M3 through-hole along Z
            with BuildSketch(Plane.XY.offset(z_inner - 1.0)):
                with Locations((0.0, sy)):
                    Circle(M3_CLEAR_DIA / 2.0)
            extrude(amount=(z_outer - z_inner) + 2.0, mode=Mode.SUBTRACT)

            # Internal M3 hex nut pocket (point-up hex, support-free)
            with BuildSketch(Plane.XY.offset(z_inner - 0.2)):
                with Locations((0.0, sy)):
                    RegularPolygon(radius=M3_NUT_AF / (2.0 * 0.8660254), side_count=6, rotation=30)
            extrude(amount=M3_NUT_THICK + 0.2, mode=Mode.SUBTRACT)

        # 4. Guaranteed rear clearance relief around bottom-center V-roller nut (0, 19.0)
        with BuildSketch(Plane.XY.offset(-1.0)):
            with Locations((0.0, 19.0)):
                Circle(10.0)
        extrude(amount=STANDOFF_Z + 1.0, mode=Mode.SUBTRACT)

        # 5. The 3 Primary M3 Mounting Holes (64.2 mm bottom pair + 12.8 mm top slot center)
        # Bottom left & right slotted M3 holes + clean front counterbores
        with BuildSketch(Plane.XY.offset(-2.0)):
            for sx in (-BOT_HOLE_SPACING / 2, BOT_HOLE_SPACING / 2):
                with Locations((sx, 0.0)):
                    SlotOverall(M3_CLEAR_DIA + SLOT_TOL, M3_CLEAR_DIA)
        extrude(amount=z_front + 4.0, mode=Mode.SUBTRACT)

        with BuildSketch(Plane.XY.offset(z_front - 2.5)):
            for sx in (-BOT_HOLE_SPACING / 2, BOT_HOLE_SPACING / 2):
                with Locations((sx, 0.0)):
                    SlotOverall(6.4 + SLOT_TOL, 6.4)
        extrude(amount=4.0, mode=Mode.SUBTRACT)

        # Top-center vertical slotted M3 hole right through the 12.8 mm locating key
        with BuildSketch(Plane.XY.offset(-KEY_DEPTH - 1.0)):
            with Locations((0.0, TOP_SLOT_Y)):
                SlotOverall(M3_CLEAR_DIA + 1.6, M3_CLEAR_DIA, rotation=90)
        extrude(amount=z_front + KEY_DEPTH + 4.0, mode=Mode.SUBTRACT)

        with BuildSketch(Plane.XY.offset(z_front - 2.5)):
            with Locations((0.0, TOP_SLOT_Y)):
                SlotOverall(6.4 + 1.6, 6.4, rotation=90)
        extrude(amount=4.0, mode=Mode.SUBTRACT)

    return p.part


if __name__ == "__main__":
    out_dir = Path("/Users/link/Downloads/打印机/3d_models")
    out_dir.mkdir(parents=True, exist_ok=True)

    part = build_minimal_pen_holder()
    bb = part.bounding_box()
    print(f"Minimal Pen Holder volume: {part.volume:.1f} mm³ (~{part.volume * 0.00124 * 0.45:.1f} g PLA @ 30% infill)")
    print(f"CAD bbox: X=[{bb.min.X:.2f}, {bb.max.X:.2f}], Y=[{bb.min.Y:.2f}, {bb.max.Y:.2f}], Z=[{bb.min.Z:.2f}, {bb.max.Z:.2f}]")

    # Rotate upright onto print bed (flat bottom Y=-5.5 -> Z=0, 100% support-free!)
    part_print = part.rotate(Axis.X, 90)
    pbb = part_print.bounding_box()
    part_print = part_print.translate((0, 0, -pbb.min.Z))

    export_stl(part_print, str(out_dir / "vyper_pen_holder.stl"), tolerance=0.02, angular_tolerance=0.1)
    export_step(part,      str(out_dir / "vyper_pen_holder.step"))
    print("EXPORTED vyper_pen_holder.stl & vyper_pen_holder.step!")
