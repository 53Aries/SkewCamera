# Multi-Toolhead Calibration Guide

## The Problem: Skew vs Tool Alignment

When you have multiple toolheads, there are **two separate but related** calibration challenges:

### 1. **Global Axis Skew** (Affects ALL tools equally)
- Your printer's XY axes aren't perfectly perpendicular (90°)
- When you command X=100, Y=100, you don't get a perfect right angle
- This affects ALL toolheads the same way
- **Solution**: `skew_correction.py` fixes the coordinate system globally

### 2. **Tool Offset Errors** (Different for each tool)
- Each tool (T1, T2, T3) has different physical offsets from T0
- These offsets are measured in a coordinate system that might be skewed
- If the coordinate system is skewed, even "correct" offsets are wrong
- **Solution**: Measure offsets AFTER fixing skew

## Why Skew Affects Multi-Tool Alignment

Imagine your printer has 1° of XY skew, and T1 is 50mm away from T0 in X:

```
WITHOUT SKEW CORRECTION:
T0 prints at (100, 100)
Move +50mm in X to reach T1
T1 prints at (150, 100) + skew error ≈ (150, 100.87)
Result: T1 is 0.87mm off in Y!

WITH SKEW CORRECTION:
Coordinate system corrected first
T0 prints at (100, 100)
Move +50mm in X (skew-compensated)
T1 prints at (150, 100.0)
Result: Perfect alignment!
```

## Two-Phase Calibration Workflow

### Phase 1: Fix Global Skew (Do This First!)

1. **Generate calibration board** for your bed size:
   ```bash
   python skew_correction.py generate_board --bed-width 400 --bed-height 400
   ```

2. **Print the board** and place on your bed

3. **Calibrate camera** (one-time):
   ```bash
   python skew_correction.py calibrate_camera
   ```

4. **Measure skew** using ONE toolhead (T0 recommended):
   ```bash
   python skew_correction.py skew
   ```

5. **Apply skew correction** to Klipper (add to `printer.cfg`):
   ```ini
   [skew_correction]
   
   [gcode_macro _INIT_SKEW]
   gcode:
       SET_SKEW XY=0.001234 XZ=0.000456 YZ=0.000789
   ```
   
   Add to your `PRINT_START` macro:
   ```ini
   [gcode_macro PRINT_START]
   gcode:
       _INIT_SKEW
       # ... rest of start sequence
   ```

6. **Restart Klipper** and verify skew is applied

### Phase 2: Calibrate Tool Offsets

Now that the coordinate system is corrected, measure actual tool positions:

#### Method A: Camera-Based Tool Offset (Automated)

1. **Print calibration marks** with each tool:
   - Heat all tools to printing temperature
   - For each tool (T0, T1, T2, T3):
     - Move to the same nominal position (e.g., X200 Y200)
     - Extrude a small dot or cross
     - Retract and move away

2. **Run tool offset calibration**:
   ```bash
   python tool_offset_calibration.py --tools 4 --mark-type blob
   ```
   
   The script will:
   - Capture images of all printed marks
   - Detect mark positions automatically
   - Calculate offset errors
   - Generate Klipper config corrections

3. **Apply corrections** to your `printer.cfg`:
   ```ini
   [tool 1]
   gcode_offset: 35.123, 15.456, 0.500  # Updated values
   
   [tool 2]
   gcode_offset: 70.234, 15.432, 0.500
   
   [tool 3]
   gcode_offset: 105.345, 15.467, 0.500
   ```

#### Method B: Nozzle-Vision Offset (Using ChArUco Board)

Alternative approach using the calibration board:

1. **Place ChArUco board on bed**
2. **For each tool**, position nozzle at a known board coordinate
3. **Camera measures** actual nozzle position vs expected
4. **Calculate offsets** from deviations

This method is more complex but doesn't require printing.

#### Method C: Manual Test Print (Traditional)

After fixing skew, do a test print:

1. **Print overlapping lines**:
   ```gcode
   G28
   _INIT_SKEW  ; Apply skew correction
   
   ; Tool 0 baseline
   T0
   G1 X100 Y100 Z0.2 F3000
   G1 X200 Y100 E10 F1500
   
   ; Tool 1 should print on same line
   T1
   G1 X100 Y100 F3000
   G1 X200 Y100 E10 F1500
   
   ; Tool 2
   T2
   G1 X100 Y100 F3000
   G1 X200 Y100 E10 F1500
   
   ; Tool 3
   T3
   G1 X100 Y100 F3000
   G1 X200 Y100 E10 F1500
   ```

2. **Measure misalignment** with calipers or camera
3. **Adjust offsets** manually in `printer.cfg`
4. **Repeat** until aligned

## Expected Accuracy

With proper calibration:

| Bed Size | Skew Correction | Tool Offset Precision | Total Alignment |
|----------|----------------|----------------------|-----------------|
| 400×400mm | ±0.05-0.1mm | ±0.02-0.05mm | **±0.07-0.15mm** |
| 300×300mm | ±0.05-0.1mm | ±0.02-0.05mm | **±0.07-0.15mm** |
| 250×250mm | ±0.1-0.15mm | ±0.02-0.05mm | **±0.12-0.2mm** |

For your 0.4mm nozzles printing on top of each other, **±0.1-0.15mm alignment** is excellent.

## Troubleshooting

### Tools Still Don't Align After Calibration

**Check these:**
1. ✓ Skew correction is actually loaded (send `GET_SKEW` in console)
2. ✓ All tools heated to same temperature (thermal expansion)
3. ✓ Bed is at printing temperature (bed expansion)
4. ✓ Gantry is mechanically square
5. ✓ Tool mounting is rigid (no play)
6. ✓ Camera is perpendicular to bed (tilt affects measurements)

### Alignment Changes Over Time

**Common causes:**
- Temperature changes (frame/bed expansion)
- Mechanical wear (belts stretching)
- Gantry sag under tool weight
- Tool mount loosening

**Solution**: Re-run calibration periodically

### Different Alignment at Different Bed Positions

**This indicates:**
- Bed is not flat (tramming issue)
- Gantry is not perpendicular (mechanical issue)
- Non-linear skew (beyond what SET_SKEW can correct)

**Solution**: Fix mechanical issues first, then recalibrate

## Advanced: Per-Tool Skew Correction

In extreme cases where tools have different effective skew due to mounting differences:

```ini
[gcode_macro T0]
gcode:
    # Switch to tool 0
    SET_SKEW XY=0.001234 XZ=0.000456 YZ=0.000789
    # ... tool change sequence

[gcode_macro T1]
gcode:
    # Switch to tool 1 with slightly different skew
    SET_SKEW XY=0.001256 XZ=0.000456 YZ=0.000789
    # ... tool change sequence
```

This is rarely needed but possible if tools are mounted differently.

## Summary

**Key Points:**
1. ✓ Skew affects all tools equally - fix it first
2. ✓ Tool offsets are measured AFTER skew correction
3. ✓ Use this camera system for both skew AND offset measurement
4. ✓ Expect ±0.1-0.15mm total alignment accuracy
5. ✓ Re-calibrate after mechanical changes or temperature shifts

**Workflow:**
```
Fix Skew → Measure Tool Offsets → Test Print → Adjust → Done
    ↑                                   ↓
    └────────── Re-run if needed ───────┘
```

Your 4-toolhead printer can achieve excellent alignment by treating skew and offsets as separate but sequential calibration steps!
