import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import random
import torch

from .sr_util import get_paths_from_npys, brats_transform_augment


class SYNTHRAD_PELVIS_384x320(Dataset):
    """
    SynthRAD Pelvis dataset with original aspect ratio (384x320)
    """
    def __init__(self, dataroot, img_size, split='train', data_len=-1):
        self.img_size = img_size  # Will be 384 (height)
        self.data_len = data_len
        self.split = split

        # MR과 CT 폴더 경로
        mr_root = dataroot + '/MR/'
        ct_root = dataroot + '/CT/'

        # NPY 파일 경로 가져오기
        self.mr_npy_path, self.ct_npy_path = get_paths_from_npys(mr_root, ct_root)
        self.data_len = len(self.mr_npy_path)

    def __len__(self):
        return self.data_len

    def __getitem__(self, index):
        # 파일명에서 case_name 추출
        base_name = self.mr_npy_path[index].split('/')[-1]
        case_name = base_name.split('.')[0]

        # MR과 CT NPY 파일 로드
        mr_npy = np.load(self.mr_npy_path[index])
        mr_img = Image.fromarray(mr_npy)

        ct_npy = np.load(self.ct_npy_path[index])
        ct_img = Image.fromarray(ct_npy)

        # 원본 비율 유지: 384x320으로 resize
        mr_img = mr_img.resize((320, 384))  # PIL은 (width, height) 순서
        ct_img = ct_img.resize((320, 384))

        # Augmentation 적용
        [mr_img, ct_img] = brats_transform_augment(
            [mr_img, ct_img], split=self.split)

        # MR을 input (LD), CT를 target (FD)로 반환
        return {'FD': ct_img, 'LD': mr_img, 'case_name': case_name}
