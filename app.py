from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18
from torchvision.models.segmentation import deeplabv3_resnet50


HEIGHT, WIDTH = 128, 800
CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
THRESHOLDS = [0.075, 0.10, 0.15, 0.20]
MIN_AREAS = [64, 128, 64, 512]
WEIGHTS = {"candidate": 0.65, "baseline": 0.20, "unet": 0.15}
MODEL_FILES = {
    "candidate": "deeplabv3_pairwise_candidate_v4.pth",
    "baseline": "deeplabv3_resnet50_best.pth",
    "unet": "pretrained_unet_best.pth",
}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DeepLabV3Gray(nn.Module):
    def __init__(self, out_channels=4):
        super().__init__()
        self.net = deeplabv3_resnet50(weights=None, weights_backbone=None)
        self.net.classifier[-1] = nn.Conv2d(256, out_channels, 1)
        self.net.aux_classifier = None
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = x.repeat(1, 3, 1, 1)
        x = (x - self.imagenet_mean) / self.imagenet_std
        return self.net(x)["out"]


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], dim=1))


class PretrainedUNet(nn.Module):
    def __init__(self, out_channels=4):
        super().__init__()
        encoder = resnet18(weights=None)
        self.conv1, self.bn1, self.relu = encoder.conv1, encoder.bn1, encoder.relu
        self.maxpool = encoder.maxpool
        self.layer1, self.layer2 = encoder.layer1, encoder.layer2
        self.layer3, self.layer4 = encoder.layer3, encoder.layer4
        self.d4 = DecoderBlock(512, 256, 256)
        self.d3 = DecoderBlock(256, 128, 128)
        self.d2 = DecoderBlock(128, 64, 64)
        self.d1 = DecoderBlock(64, 64, 32)
        self.out = nn.Conv2d(32, out_channels, 1)
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        size = x.shape[-2:]
        x = x.repeat(1, 3, 1, 1)
        x = (x - self.imagenet_mean) / self.imagenet_std
        s1 = self.relu(self.bn1(self.conv1(x)))
        s2 = self.layer1(self.maxpool(s1))
        s3 = self.layer2(s2)
        s4 = self.layer3(s3)
        bottleneck = self.layer4(s4)
        x = self.d4(bottleneck, s4)
        x = self.d3(x, s3)
        x = self.d2(x, s2)
        x = self.d1(x, s1)
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        return self.out(x)


@st.cache_resource(show_spinner="Loading trained models...")
def load_models():
    model_dir = Path(__file__).resolve().parent / "models"
    missing = [filename for filename in MODEL_FILES.values() if not (model_dir / filename).is_file()]
    if missing:
        raise FileNotFoundError("Missing checkpoint files in models/: " + ", ".join(missing))

    loaded = {}
    for name, filename in MODEL_FILES.items():
        model = PretrainedUNet() if name == "unet" else DeepLabV3Gray()
        state = torch.load(model_dir / filename, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        loaded[name] = model.to(DEVICE).eval()
    return loaded


def read_image(uploaded_file):
    raw = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Unable to read the uploaded image.")
    return image


def prepare_image(image):
    if image.shape != (HEIGHT, WIDTH):
        image = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    x = np.ascontiguousarray(image.astype(np.float32) / 255.0)
    return torch.from_numpy(x[None, None]).to(DEVICE)


@torch.inference_mode()
def predict(models, image):
    x = prepare_image(image)
    result = None
    context = torch.amp.autocast("cuda") if DEVICE.type == "cuda" else nullcontext()

    for name, weight in WEIGHTS.items():
        model = models[name]
        with context:
            p = torch.sigmoid(model(x)).float()
            ph = torch.sigmoid(model(torch.flip(x, dims=[-1]))).float()
            ph = torch.flip(ph, dims=[-1])
            pv = torch.sigmoid(model(torch.flip(x, dims=[-2]))).float()
            pv = torch.flip(pv, dims=[-2])
            phv = torch.sigmoid(model(torch.flip(x, dims=[-2, -1]))).float()
            phv = torch.flip(phv, dims=[-2, -1])

        averaged = 0.25 * (p + ph + pv + phv)
        term = averaged * weight
        result = term if result is None else result + term

    probs = result[0].cpu().numpy()
    masks = []
    for i, probability in enumerate(probs):
        if image.shape != (HEIGHT, WIDTH):
            probability = cv2.resize(
                probability, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR
            )
        mask = np.ascontiguousarray((probability >= THRESHOLDS[i]).astype(np.uint8))
        if int(mask.sum()) < MIN_AREAS[i]:
            mask[:] = 0
        masks.append(mask)
    return np.stack(masks)


def make_overlay(image, masks):
    overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    colors = [(230, 70, 70), (65, 155, 230), (240, 185, 70), (65, 185, 115)]
    for i, color in enumerate(colors):
        selected = masks[i].astype(bool)
        overlay[selected] = (
            0.55 * overlay[selected] + 0.45 * np.asarray(color)
        ).astype(np.uint8)
    return overlay


st.set_page_config(page_title="SurfaceGuard AI", layout="wide")
st.title("SurfaceGuard AI")
st.write("Upload an industrial surface image to identify and locate possible defects.")

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    try:
        image = read_image(uploaded)
        st.image(image, caption="Uploaded image", use_container_width=True, clamp=True)

        if st.button("Detect defects", type="primary"):
            with st.spinner("Running segmentation..."):
                models = load_models()
                masks = predict(models, image)

            st.subheader("Prediction")
            st.image(make_overlay(image, masks), caption="Detected regions", use_container_width=True)

            columns = st.columns(2)
            for i, name in enumerate(CLASSES):
                with columns[i % 2]:
                    st.markdown(f"**{name}**")
                    st.image(masks[i] * 255, clamp=True, use_container_width=True)
                    st.write(f"Predicted pixels: {int(masks[i].sum()):,}")

            if not masks.any():
                st.info("No defect regions detected using the current settings.")
            st.caption("These are model predictions and should be reviewed before making inspection decisions.")
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        st.error(str(error))
