"""Separate up/down dataset entry points; reuse unchanged P/S crop and MAT code."""
from .dataset_ps import (DataLoaderTrainPS, DataLoaderValPS, DataLoaderTestPS,
                         _paired_mat_lists)


class DataLoaderTrainUpDown(DataLoaderTrainPS):
    def __init__(self, rgb_dir, img_options=None, target_transform=None, s_polarity=1):
        if s_polarity != 1:
            raise ValueError('Up/down labels retain their physical polarity; require s_polarity=1.')
        self.target_transform = target_transform
        self.img_options = img_options or {}
        self.s_polarity = 1
        self.target_p_filenames, self.target_s_filenames = _paired_mat_lists(
            rgb_dir, 'target_up', 'target_down')
        self.tar_size = len(self.target_p_filenames)


class DataLoaderValUpDown(DataLoaderValPS):
    def __init__(self, rgb_dir, target_transform=None, s_polarity=1):
        if s_polarity != 1:
            raise ValueError('Up/down labels retain their physical polarity; require s_polarity=1.')
        self.target_transform = target_transform
        self.s_polarity = 1
        self.target_p_filenames, self.target_s_filenames = _paired_mat_lists(
            rgb_dir, 'target_up', 'target_down')
        self.tar_size = len(self.target_p_filenames)


def get_updown_training_data(rgb_dir, img_options=None, s_polarity=1):
    return DataLoaderTrainUpDown(rgb_dir, img_options, s_polarity=s_polarity)


def get_updown_validation_data(rgb_dir, s_polarity=1):
    return DataLoaderValUpDown(rgb_dir, s_polarity=s_polarity)


def get_updown_test_data(rgb_dir):
    return DataLoaderTestPS(rgb_dir)
