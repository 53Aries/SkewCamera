#!/usr/bin/env python3
"""
Multi-toolhead offset calibration using camera vision.

PREREQUISITE: Run skew_correction.py first to fix global axis skew!

This script helps calibrate tool offsets for multi-toolhead printers by:
1. Having each tool print a calibration mark
2. Using camera vision to measure actual positions
3. Calculating offset corrections for Klipper

Workflow:
1. Run skew calibration first (skew_correction.py)
2. Apply SET_SKEW to Klipper
3. Print calibration marks with each tool
4. Run this script to measure and calculate offsets
"""

import cv2 as cv
import numpy as np
import argparse
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


class ToolOffsetCalibrator:
    """Calibrate tool offsets using camera vision."""
    
    def __init__(self, num_tools=4, camera_index=0):
        self.num_tools = num_tools
        self.camera_index = camera_index
        self.camera_matrix = None
        self.dist_coeffs = None
        self.tool_positions = {}  # {tool_id: (x_mm, y_mm)}
        
    def load_camera_calibration(self, calibration_file='camera_calibration.npz'):
        """Load camera intrinsics from previous calibration."""
        try:
            data = np.load(calibration_file)
            self.camera_matrix = data['camera_matrix']
            self.dist_coeffs = data['dist_coeffs']
            logger.info(f"Loaded camera calibration from {calibration_file}")
            return True
        except FileNotFoundError:
            logger.warning(f"Camera calibration not found. Run 'skew_correction.py calibrate_camera' first!")
            return False
    
    def detect_calibration_mark(self, image, mark_type='circle'):
        """
        Detect a calibration mark in the image.
        
        Args:
            image: Input image
            mark_type: 'circle', 'cross', or 'blob'
            
        Returns:
            (x_px, y_px) center position in pixels, or None if not found
        """
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        
        if mark_type == 'circle':
            # Detect circular marks using HoughCircles
            circles = cv.HoughCircles(
                gray, cv.HOUGH_GRADIENT, dp=1, minDist=50,
                param1=50, param2=30, minRadius=5, maxRadius=50
            )
            if circles is not None:
                circles = np.uint16(np.around(circles))
                # Return the most prominent circle
                x, y, r = circles[0][0]
                return (float(x), float(y))
        
        elif mark_type == 'blob':
            # Use blob detector for printed dots
            params = cv.SimpleBlobDetector_Params()
            params.filterByArea = True
            params.minArea = 50
            params.maxArea = 5000
            params.filterByCircularity = True
            params.minCircularity = 0.5
            
            detector = cv.SimpleBlobDetector_create(params)
            keypoints = detector.detect(gray)
            
            if keypoints:
                # Return largest blob
                largest = max(keypoints, key=lambda k: k.size)
                return (largest.pt[0], largest.pt[1])
        
        elif mark_type == 'cross':
            # Detect cross/corner patterns
            corners = cv.goodFeaturesToTrack(
                gray, maxCorners=10, qualityLevel=0.01, minDistance=10
            )
            if corners is not None and len(corners) > 0:
                # Return center of detected corners
                center = np.mean(corners[:, 0, :], axis=0)
                return (float(center[0]), float(center[1]))
        
        return None
    
    def capture_tool_position(self, tool_id, mark_type='blob'):
        """
        Capture and measure the position of a calibration mark for a specific tool.
        
        Args:
            tool_id: Tool number (0, 1, 2, 3)
            mark_type: Type of calibration mark to detect
            
        Returns:
            True if successful
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"TOOL {tool_id} CALIBRATION")
        logger.info(f"{'='*60}")
        logger.info(f"\nInstructions:")
        logger.info(f"1. Position Tool {tool_id} at your calibration location")
        logger.info(f"2. Print a small calibration mark (dot, cross, or circle)")
        logger.info(f"3. Move the tool out of the camera view")
        logger.info(f"4. Press ENTER when ready to capture image...")
        
        input()
        
        # Capture image
        cap = cv.VideoCapture(self.camera_index)
        if not cap.isOpened():
            logger.error(f"Failed to open camera {self.camera_index}")
            return False
        
        logger.info("Capturing image...")
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            logger.error("Failed to capture image")
            return False
        
        # Undistort if we have calibration
        if self.camera_matrix is not None:
            frame = cv.undistort(frame, self.camera_matrix, self.dist_coeffs)
        
        # Detect the mark
        logger.info(f"Detecting {mark_type} mark...")
        position = self.detect_calibration_mark(frame, mark_type)
        
        if position is None:
            logger.error(f"Could not detect calibration mark for Tool {tool_id}")
            logger.info("Trying manual selection...")
            
            # Allow manual selection
            cv.imshow(f"Tool {tool_id} - Click on calibration mark", frame)
            position = None
            
            def mouse_callback(event, x, y, flags, param):
                nonlocal position
                if event == cv.EVENT_LBUTTONDOWN:
                    position = (float(x), float(y))
                    cv.destroyAllWindows()
            
            cv.setMouseCallback(f"Tool {tool_id} - Click on calibration mark", mouse_callback)
            cv.waitKey(0)
            
            if position is None:
                logger.error("Manual selection cancelled")
                return False
        
        # Store position (in pixels for now)
        self.tool_positions[tool_id] = position
        logger.info(f"Tool {tool_id} mark detected at pixel position: ({position[0]:.1f}, {position[1]:.1f})")
        
        # Save image for reference
        output_path = f"tool_{tool_id}_calibration.jpg"
        cv.circle(frame, (int(position[0]), int(position[1])), 10, (0, 255, 0), 2)
        cv.imwrite(output_path, frame)
        logger.info(f"Saved marked image to {output_path}")
        
        return True
    
    def calculate_offsets(self, mm_per_pixel=None, reference_tool=0):
        """
        Calculate tool offset corrections based on measured positions.
        
        Args:
            mm_per_pixel: Conversion factor (if None, will estimate from camera FOV)
            reference_tool: Tool to use as reference (typically T0)
            
        Returns:
            Dictionary of offset corrections {tool_id: (dx_mm, dy_mm)}
        """
        if len(self.tool_positions) < 2:
            logger.error("Need at least 2 tool positions to calculate offsets")
            return None
        
        if reference_tool not in self.tool_positions:
            logger.error(f"Reference tool T{reference_tool} not measured")
            return None
        
        # Estimate mm/pixel if not provided
        if mm_per_pixel is None:
            # Typical webcam at ~300mm distance covers ~400mm width
            # Assuming 1280px width camera
            mm_per_pixel = 400.0 / 1280.0  # ~0.31 mm/px
            logger.info(f"Using estimated conversion: {mm_per_pixel:.3f} mm/pixel")
        
        ref_x, ref_y = self.tool_positions[reference_tool]
        offsets = {}
        
        logger.info(f"\n{'='*60}")
        logger.info(f"OFFSET CALCULATIONS (relative to T{reference_tool})")
        logger.info(f"{'='*60}")
        
        for tool_id, (x_px, y_px) in sorted(self.tool_positions.items()):
            if tool_id == reference_tool:
                offsets[tool_id] = (0.0, 0.0)
                logger.info(f"T{tool_id}: Reference tool (0.0, 0.0)")
                continue
            
            # Calculate pixel difference
            dx_px = x_px - ref_x
            dy_px = y_px - ref_y
            
            # Convert to mm
            dx_mm = dx_px * mm_per_pixel
            dy_mm = dy_px * mm_per_pixel
            
            offsets[tool_id] = (dx_mm, dy_mm)
            
            logger.info(f"T{tool_id}: Offset = ({dx_mm:+.3f}, {dy_mm:+.3f}) mm")
            logger.info(f"      Pixel delta = ({dx_px:+.1f}, {dy_px:+.1f}) px")
        
        return offsets
    
    def generate_klipper_config(self, offsets, current_offsets=None):
        """
        Generate Klipper configuration for tool offsets.
        
        Args:
            offsets: Calculated offset corrections {tool_id: (dx, dy)}
            current_offsets: Current offsets from Klipper config {tool_id: (x, y, z)}
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"KLIPPER CONFIGURATION")
        logger.info(f"{'='*60}")
        
        logger.info("\nAdd these corrections to your printer.cfg:\n")
        
        for tool_id in sorted(offsets.keys()):
            if tool_id == 0:
                continue  # T0 is reference
            
            dx, dy = offsets[tool_id]
            
            # If we have current offsets, calculate new values
            if current_offsets and tool_id in current_offsets:
                curr_x, curr_y, curr_z = current_offsets[tool_id]
                new_x = curr_x + dx
                new_y = curr_y + dy
                
                logger.info(f"# Tool {tool_id}:")
                logger.info(f"# Current: gcode_offset: {curr_x:.3f}, {curr_y:.3f}, {curr_z:.3f}")
                logger.info(f"# Correction: {dx:+.3f}, {dy:+.3f}")
                logger.info(f"[tool {tool_id}]")
                logger.info(f"gcode_offset: {new_x:.3f}, {new_y:.3f}, {curr_z:.3f}")
                logger.info("")
            else:
                logger.info(f"# Tool {tool_id}: Apply correction {dx:+.3f}, {dy:+.3f}")
                logger.info(f"# Add this to your current X,Y offsets")
                logger.info("")


def main():
    parser = argparse.ArgumentParser(
        description="Multi-toolhead offset calibration using camera vision",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
WORKFLOW:
1. Run skew_correction.py first to fix global axis skew
2. Apply SET_SKEW to Klipper (add to printer.cfg)
3. For each tool, print a calibration mark at a known location
4. Run this script to measure positions and calculate offsets

EXAMPLE:
  python tool_offset_calibration.py --tools 4 --mark-type blob

CALIBRATION MARK OPTIONS:
  - blob: Small printed dot (recommended for extruded marks)
  - circle: Circular pattern
  - cross: Cross/corner pattern
        """
    )
    
    parser.add_argument('--tools', type=int, default=4,
                       help='Number of toolheads (default: 4)')
    parser.add_argument('--mark-type', choices=['blob', 'circle', 'cross'],
                       default='blob',
                       help='Type of calibration mark (default: blob)')
    parser.add_argument('--camera', type=int, default=0,
                       help='Camera index (default: 0)')
    parser.add_argument('--mm-per-pixel', type=float, default=None,
                       help='Manual mm/pixel conversion factor')
    parser.add_argument('--reference-tool', type=int, default=0,
                       help='Reference tool (default: 0)')
    
    args = parser.parse_args()
    
    logger.info("="*60)
    logger.info("MULTI-TOOLHEAD OFFSET CALIBRATION")
    logger.info("="*60)
    logger.info(f"\nConfiguration:")
    logger.info(f"  Number of tools: {args.tools}")
    logger.info(f"  Mark type: {args.mark_type}")
    logger.info(f"  Reference tool: T{args.reference_tool}")
    
    # Create calibrator
    calibrator = ToolOffsetCalibrator(args.tools, args.camera)
    
    # Load camera calibration if available
    calibrator.load_camera_calibration()
    
    # Capture each tool
    logger.info(f"\n{'='*60}")
    logger.info(f"STEP 1: CAPTURE CALIBRATION MARKS")
    logger.info(f"{'='*60}")
    
    for tool_id in range(args.tools):
        success = calibrator.capture_tool_position(tool_id, args.mark_type)
        if not success:
            logger.error(f"Failed to capture Tool {tool_id}. Aborting.")
            return
    
    # Calculate offsets
    logger.info(f"\n{'='*60}")
    logger.info(f"STEP 2: CALCULATE OFFSET CORRECTIONS")
    logger.info(f"{'='*60}")
    
    offsets = calibrator.calculate_offsets(args.mm_per_pixel, args.reference_tool)
    
    if offsets is None:
        logger.error("Failed to calculate offsets")
        return
    
    # Generate Klipper config
    calibrator.generate_klipper_config(offsets)
    
    logger.info(f"\n{'='*60}")
    logger.info(f"CALIBRATION COMPLETE")
    logger.info(f"{'='*60}")
    logger.info("\nNext steps:")
    logger.info("1. Update your Klipper configuration with the offsets above")
    logger.info("2. Restart Klipper")
    logger.info("3. Test by printing overlapping lines with each tool")
    logger.info("4. Re-run calibration if needed for fine-tuning")


if __name__ == '__main__':
    main()
