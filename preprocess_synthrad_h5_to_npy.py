"""
HDF5 파일을 NPY 형식으로 변환하는 스크립트
SynthRAD MR-CT Pelvis 데이터셋용
"""

import h5py
import numpy as np
import os
from pathlib import Path
from tqdm import tqdm


def convert_h5_to_npy(h5_file_path, output_dir, split='train'):
    """
    HDF5 파일을 2D NPY slice로 변환

    Args:
        h5_file_path: HDF5 파일 경로
        output_dir: 출력 디렉토리 (예: data/SynthradPelvis_train)
        split: 'train' 또는 'test'
    """
    # 출력 디렉토리 생성
    mr_dir = os.path.join(output_dir, 'MR')
    ct_dir = os.path.join(output_dir, 'CT')
    os.makedirs(mr_dir, exist_ok=True)
    os.makedirs(ct_dir, exist_ok=True)

    print(f"\n{'='*80}")
    print(f"Converting {split} dataset: {h5_file_path}")
    print(f"Output directory: {output_dir}")
    print(f"{'='*80}\n")

    total_slices = 0

    with h5py.File(h5_file_path, 'r') as f:
        # MR과 CT 그룹에서 환자 ID 가져오기
        mr_patient_ids = sorted(list(f['MR'].keys()))
        ct_patient_ids = sorted(list(f['CT'].keys()))

        # 환자 ID가 동일한지 확인
        assert mr_patient_ids == ct_patient_ids, "MR and CT patient IDs don't match!"

        print(f"Total patients: {len(mr_patient_ids)}")
        print(f"First 10 patients: {mr_patient_ids[:10]}\n")

        # 각 환자별로 처리
        for patient_id in tqdm(mr_patient_ids, desc=f"Processing {split}"):
            # 3D 볼륨 로드
            mr_vol = f['MR'][patient_id][...]  # shape: (384, 320, depth)
            ct_vol = f['CT'][patient_id][...]

            # Shape 확인
            assert mr_vol.shape == ct_vol.shape, f"{patient_id}: MR and CT shapes don't match!"

            depth = mr_vol.shape[2]

            # 각 slice를 개별 NPY 파일로 저장
            for slice_idx in range(depth):
                mr_slice = mr_vol[:, :, slice_idx]  # (384, 320)
                ct_slice = ct_vol[:, :, slice_idx]

                # 파일명: patientID_sliceXXX.npy
                filename = f"{patient_id}_slice{slice_idx:03d}.npy"

                # NPY 저장 (이미 [-1, 1]로 정규화되어 있음)
                np.save(os.path.join(mr_dir, filename), mr_slice.astype(np.float64))
                np.save(os.path.join(ct_dir, filename), ct_slice.astype(np.float64))

                total_slices += 1

            if patient_id == mr_patient_ids[0]:
                print(f"\nFirst patient ({patient_id}):")
                print(f"  - Volume shape: {mr_vol.shape}")
                print(f"  - MR range: [{mr_vol.min():.3f}, {mr_vol.max():.3f}]")
                print(f"  - CT range: [{ct_vol.min():.3f}, {ct_vol.max():.3f}]")
                print(f"  - Slices: {depth}")
                print(f"  - Sample filename: {filename}\n")

    print(f"\n{'='*80}")
    print(f"Conversion completed!")
    print(f"Total slices saved: {total_slices}")
    print(f"MR slices: {mr_dir}/")
    print(f"CT slices: {ct_dir}/")
    print(f"{'='*80}\n")

    return total_slices


def verify_conversion(output_dir):
    """변환된 데이터 검증"""
    mr_dir = os.path.join(output_dir, 'MR')
    ct_dir = os.path.join(output_dir, 'CT')

    mr_files = sorted([f for f in os.listdir(mr_dir) if f.endswith('.npy')])
    ct_files = sorted([f for f in os.listdir(ct_dir) if f.endswith('.npy')])

    print(f"\n{'='*80}")
    print(f"Verification: {output_dir}")
    print(f"{'='*80}")
    print(f"MR files: {len(mr_files)}")
    print(f"CT files: {len(ct_files)}")
    print(f"Files match: {mr_files == ct_files}")

    if mr_files and ct_files:
        # 첫 번째 파일 로드 테스트
        mr_sample = np.load(os.path.join(mr_dir, mr_files[0]))
        ct_sample = np.load(os.path.join(ct_dir, ct_files[0]))

        print(f"\nSample file: {mr_files[0]}")
        print(f"  - MR shape: {mr_sample.shape}")
        print(f"  - CT shape: {ct_sample.shape}")
        print(f"  - MR dtype: {mr_sample.dtype}")
        print(f"  - CT dtype: {ct_sample.dtype}")
        print(f"  - MR range: [{mr_sample.min():.3f}, {mr_sample.max():.3f}]")
        print(f"  - CT range: [{ct_sample.min():.3f}, {ct_sample.max():.3f}]")

    print(f"{'='*80}\n")


if __name__ == "__main__":
    # 프로젝트 루트 디렉토리
    project_root = "/SSD5_8TB/Daniel/14_fastddpm/Fast-DDPM"

    # HDF5 파일 경로
    train_h5 = "/SSD5_8TB/Daniel/RegistFormer_develop/data/SynthRAD_MR_CT_Pelvis/train/Ver3_AllPatientSameSize_final_2.h5"
    test_h5 = "/SSD5_8TB/Daniel/RegistFormer_develop/data/SynthRAD_MR_CT_Pelvis/test/Ver3_AllPatientSameSize_final_2.h5"

    # 출력 디렉토리
    train_output = os.path.join(project_root, "data", "SynthradPelvis_train")
    test_output = os.path.join(project_root, "data", "SynthradPelvis_test")

    # Train 데이터 변환
    print("\n" + "="*80)
    print("STEP 1: Converting TRAIN dataset")
    print("="*80)
    train_slices = convert_h5_to_npy(train_h5, train_output, split='train')
    verify_conversion(train_output)

    # Test 데이터 변환
    print("\n" + "="*80)
    print("STEP 2: Converting TEST dataset")
    print("="*80)
    test_slices = convert_h5_to_npy(test_h5, test_output, split='test')
    verify_conversion(test_output)

    # 최종 요약
    print("\n" + "="*80)
    print("FINAL SUMMARY")
    print("="*80)
    print(f"Train slices: {train_slices}")
    print(f"Test slices: {test_slices}")
    print(f"Total slices: {train_slices + test_slices}")
    print(f"\nOutput directories:")
    print(f"  - {train_output}/MR/")
    print(f"  - {train_output}/CT/")
    print(f"  - {test_output}/MR/")
    print(f"  - {test_output}/CT/")
    print("="*80)
    print("\nConversion completed successfully! ✓")
    print("You can now train with: --dataset SYNTHRAD_PELVIS")
    print("="*80 + "\n")
