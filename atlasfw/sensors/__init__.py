"""Sensor feeds and models shared by perception modules.

    device        binding contract -> SensorContext
    sources       frame sources (sim, OpenCV/V4L2, recorded files, ENVI, Gazebo)
    thermal       counts -> Celsius, stats, hotspots
    hyperspectral ENVI I/O, indices, spectral angle mapper, synthetic library
    detectors     colour segmentation, YOLO ONNX, Ultralytics
    service       reply/error plumbing for module servers
"""
from .device import SensorContext, SensorError

__all__ = ["SensorContext", "SensorError"]
