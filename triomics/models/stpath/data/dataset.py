import torch


def rescale_coords(coords, new_max=100):
    """Rescale coordinates to [0, new_max] while preserving aspect."""
    min_coords = torch.min(coords, dim=0).values
    max_coords = torch.max(coords, dim=0).values
    coord_range = max_coords - min_coords
    scaled_coords = (coords - min_coords) / coord_range * new_max
    return scaled_coords
