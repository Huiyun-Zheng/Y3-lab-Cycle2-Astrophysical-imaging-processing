import math


def electron_rate_header(header):
    """Convert the raw mosaic ADU/s zero point in a private header copy."""
    calibrated = header.copy()
    calibrated["MAGZPT"] += 2.5 * math.log10(header["GAIN"])
    return calibrated
