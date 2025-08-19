import pandas as pd
import numpy as np

def create_departure_quality(departure_hour):
    """Business-friendly departure times: 8-10am = 1.0, fade off from there"""
    quality = np.where(
        (departure_hour >= 8) & (departure_hour <= 10), 1.0,
        np.where(
            (departure_hour >= 6) & (departure_hour <= 12), 0.8,
            np.where(
                (departure_hour >= 13) & (departure_hour <= 18), 0.6,
                0.3
            )
        )
    )
    return quality