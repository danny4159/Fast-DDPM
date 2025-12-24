# SynthRAD Pelvis MR-to-CT Translation with Fast-DDPM

본 가이드는 SynthRAD Pelvis 데이터셋을 사용하여 MR에서 CT로 변환하는 Fast-DDPM 모델을 학습하는 방법을 안내합니다.

## 📊 데이터 준비 (완료!)

HDF5 파일이 NPY 형식으로 변환되었습니다:

```
data/
├── SynthradPelvis_train/
│   ├── MR/  (9,544 slices)
│   └── CT/  (9,544 slices)
└── SynthradPelvis_test/
    ├── MR/  (2,971 slices)
    └── CT/  (2,971 slices)
```

각 파일명 형식: `{환자ID}_slice{번호}.npy` (예: `1PA001_slice000.npy`)

## 🚀 학습 시작

### Fast-DDPM 학습 (10 steps, 권장)

```bash
CUDA_VISIBLE_DEVICES=1 python fast_ddpm_main.py \
  --config synthrad_pelvis_linear.yml \
  --dataset SYNTHRAD_PELVIS \
  --exp ./exp \
  --doc synthrad_pelvis_fast_ddpm_10steps \
  --scheduler_type uniform \
  --timesteps 10
```

**주요 파라미터:**
- `--config`: 설정 파일 (synthrad_pelvis_linear.yml)
- `--dataset`: SYNTHRAD_PELVIS
- `--exp`: 실험 결과 저장 경로
- `--doc`: 모델/실험 이름
- `--scheduler_type`: uniform 또는 non-uniform
- `--timesteps`: Fast-DDPM의 time steps (기본 10, 논문 권장값)

### TensorBoard 실시간 모니터링

학습 중 다른 터미널에서:

```bash
tensorboard --logdir ./exp/tensorboard/synthrad_pelvis_fast_ddpm_10steps --port 6006
```

브라우저에서 `http://localhost:6006` 접속

**확인 가능한 내용:**
- **SCALARS > loss**: 학습 손실 그래프
- **IMAGES > samples**: 5000 step마다 생성되는 샘플 이미지
  - 왼쪽: Input (MR)
  - 가운데: Ground Truth (CT)
  - 오른쪽: Output (Generated CT)
  - Step을 슬라이더로 조절하여 5000, 10000, 15000... 단계별 진행 상황 확인

## 🔍 추론 (Sampling)

학습 완료 후 테스트 데이터에 대해 추론:

```bash
CUDA_VISIBLE_DEVICES=1 python fast_ddpm_main.py \
  --config synthrad_pelvis_linear.yml \
  --dataset SYNTHRAD_PELVIS \
  --exp ./exp \
  --doc synthrad_pelvis_fast_ddpm_10steps \
  --sample \
  --fid \
  --scheduler_type uniform \
  --timesteps 10
```

결과는 `./exp/image_samples/synthrad_pelvis_fast_ddpm_10steps/images_fid/`에 저장됩니다.

## 📈 DDPM 학습 (비교용, 1000 steps)

Fast-DDPM과 비교하기 위해 원본 DDPM 학습:

```bash
CUDA_VISIBLE_DEVICES=1 python ddpm_main.py \
  --config synthrad_pelvis_linear.yml \
  --dataset SYNTHRAD_PELVIS \
  --exp ./exp \
  --doc synthrad_pelvis_ddpm_1000steps \
  --timesteps 1000
```

## ⚙️ 설정 파일 수정

`configs/synthrad_pelvis_linear.yml`에서 하이퍼파라미터 조정 가능:

```yaml
training:
    batch_size: 16          # GPU 메모리에 따라 조정 (8, 4 등)
    snapshot_freq: 100000   # 체크포인트 저장 주기

optim:
    lr: 0.00002            # Learning rate
```

## 📁 저장 경로

학습 중 생성되는 파일들:

```
exp/
├── logs/synthrad_pelvis_fast_ddpm_10steps/
│   ├── stdout.txt                    # 학습 로그
│   └── config.yml                    # 사용된 설정
├── tensorboard/synthrad_pelvis_fast_ddpm_10steps/
│   └── events.out.tfevents.*        # TensorBoard 로그
└── checkpoint/
    ├── ckpt_5000.pth                 # Step별 체크포인트
    ├── ckpt_10000.pth
    └── ckpt.pth                      # 최신 체크포인트
```

## 🎯 핵심 기능

### 1. 자동 크기 조정
원본 이미지 크기(384×320) → 256×256으로 자동 resize

### 2. 정규화
데이터는 이미 [-1, 1] 범위로 정규화되어 있음

### 3. TensorBoard 시각화
- 5000 step마다 같은 샘플에 대한 진행 상황 자동 저장
- Input, Ground Truth, Output을 나란히 비교 가능
- Step 슬라이더로 학습 진행 상황 시각화

### 4. 환자/Slice 추적
파일명에 환자 ID와 슬라이스 번호 포함 (`1PA001_slice000.npy`)

## 💡 팁

1. **GPU 메모리 부족 시**: `configs/synthrad_pelvis_linear.yml`에서 `batch_size` 줄이기
2. **학습 속도**: Fast-DDPM(10 steps)은 DDPM(1000 steps) 대비 약 100배 빠름
3. **품질 vs 속도**: timesteps를 조정하여 품질-속도 트레이드오프 조절 (10, 20, 50, 100...)
4. **Non-uniform sampling**: `--scheduler_type non-uniform`으로 다른 샘플링 전략 시도

## 📚 참고

- 논문: Fast-DDPM: Fast Denoising Diffusion Probabilistic Models for Medical Image-to-Image Generation (JBHI 2025)
- 원본 코드: https://github.com/miracle-mimi/Fast-DDPM

---

**데이터 통계:**
- Train: 112 환자, 9,544 slices
- Test: 34 환자, 2,971 slices
- 이미지 형식: Grayscale, 384×320 → 256×256
- 값 범위: [-1.0, 1.0]
