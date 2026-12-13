"""Model builders. Every model follows the same contract (see docs/MODEL_CONTRACT.md):

- input  "image": float32 (N, 128, 128, 3), RGB, raw pixels 0..255. Normalisation is done INSIDE the model,
  so the App (raw pixels) and the XAI notebook (PREPROCESS="raw") keep working unchanged.
- output "probs": softmax probabilities in the order of config.CLASS_NAMES.
- ResNet50 / VGG16 also expose "logits" (pre-softmax, for Grad-CAM / Grad-CAM++) and a flat Functional graph, so
  any backbone conv layer is reachable with model.get_layer(name) (the old Sequential([backbone, ...]) hid them).
- The CNN keeps Dense(4, softmax) as its last layer and names its penultimate layer "features": the hybrid
  CNN + XGBoost and the XAI notebook's auto-detection rely on that.
"""
import numpy as np
import tensorflow as tf

from src.config import CLASS_NAMES, IMG_SIZE

L = tf.keras.layers
N_CLASSES = len(CLASS_NAMES)
INPUT_SHAPE = (*IMG_SIZE, 3)

BACKBONES = {
    "resnet50": dict(app=tf.keras.applications.ResNet50, last_conv="conv5_block3_out",
                     alt_conv="conv4_block6_out", top_block="conv5_"),
    "vgg16": dict(app=tf.keras.applications.VGG16, last_conv="block5_conv3",
                  alt_conv="block4_conv3", top_block="block5_"),
}
IMAGENET_BGR_MEAN = np.array([103.939, 116.779, 123.68], dtype="float32")  # keras "caffe" mode (ResNet50, VGG16)


# ---------------------------------------------------------------------------------------------- preprocessing
def imagenet_caffe_preprocess(x, name="imagenet_preprocess"):
    """Same maths as keras.applications.{resnet50,vgg16}.preprocess_input (RGB->BGR, minus ImageNet mean), as a
    frozen 1x1 Conv2D. A standard layer (not a Lambda) so the saved model loads anywhere without custom code."""
    layer = L.Conv2D(3, 1, use_bias=True, trainable=False, name=name)
    y = layer(x)
    kernel = np.zeros((1, 1, 3, 3), dtype="float32")
    for out_channel, in_channel in enumerate((2, 1, 0)):  # output B, G, R <- input R, G, B
        kernel[0, 0, in_channel, out_channel] = 1.0
    layer.set_weights([kernel, -IMAGENET_BGR_MEAN])
    return y


# ---------------------------------------------------------------------------------------------- heads
def _head_layers(head: str):
    if head == "compact":
        return [L.Dropout(0.3, name="head_drop1"), L.Dense(256, activation="relu", name="head_dense"),
                L.Dropout(0.3, name="head_drop2")]
    if head == "original":  # the head of the original notebooks
        return [L.BatchNormalization(name="head_bn"), L.Dense(2048, activation="relu", name="head_d1"),
                L.Dense(512, activation="relu", name="head_d2"), L.Dense(256, activation="relu", name="head_d3"),
                L.Dense(64, activation="relu", name="head_d4")]
    raise ValueError(f"unknown head {head!r}")


def _apply_head(x, head: str):
    for layer in _head_layers(head):
        x = layer(x)
    logits = L.Dense(N_CLASSES, name="logits")(x)
    return L.Activation("softmax", dtype="float32", name="probs")(logits)


def build_head_model(in_dim: int, head: str) -> tf.keras.Model:
    """The classification head alone, trained on cached backbone features (stage 1). Same layer names as the full
    model, so its weights are copied over with copy_weights_by_name()."""
    inputs = L.Input((in_dim,), name="gap_features")
    return tf.keras.Model(inputs, _apply_head(inputs, head), name=f"head_{head}")


def copy_weights_by_name(src: tf.keras.Model, dst: tf.keras.Model) -> int:
    n = 0
    for layer in src.layers:
        if layer.weights:
            dst.get_layer(layer.name).set_weights(layer.get_weights())
            n += 1
    return n


# ---------------------------------------------------------------------------------------------- transfer models
def build_transfer(arch: str, head: str = "compact", internal_size: int = IMG_SIZE[0],
                   weights: str = "imagenet") -> tf.keras.Model:
    """ResNet50 / VGG16 as ONE flat Functional graph: image -> [resize] -> imagenet_preprocess -> backbone
    -> gap -> head -> logits -> probs. The backbone starts frozen."""
    spec = BACKBONES[arch]
    inputs = L.Input(INPUT_SHAPE, name="image")
    x = inputs
    if internal_size != IMG_SIZE[0]:
        x = L.Resizing(internal_size, internal_size, interpolation="bilinear", name="resize")(x)
    x = imagenet_caffe_preprocess(x)

    # Built without weights on our own tensor (keeps the graph flat), then ImageNet weights are copied BY NAME:
    # keras loads application weights by layer order, which an extra layer in the graph would shift.
    base = spec["app"](include_top=False, weights=None, input_tensor=x)
    if weights == "imagenet":
        ref = spec["app"](include_top=False, weights="imagenet", input_shape=(None, None, 3))
        copied = copy_weights_by_name(ref, base)
        expected = sum(1 for l in base.layers if l.weights and l.name != "imagenet_preprocess")
        assert copied == expected, f"copied ImageNet weights into {copied} layers, expected {expected}"
        del ref
    for layer in base.layers:
        layer.trainable = False

    features = L.GlobalAveragePooling2D(name="gap")(base.output)
    return tf.keras.Model(inputs, _apply_head(features, head), name=f"{arch}_{head}_{internal_size}")


def feature_extractor(model: tf.keras.Model, layer: str = "gap") -> tf.keras.Model:
    return tf.keras.Model(model.input, model.get_layer(layer).output, name=f"{model.name}_{layer}")


def unfreeze_top_block(model: tf.keras.Model, arch: str) -> list:
    """Stage 2: make the last backbone block trainable. BatchNorm layers stay frozen (inference mode), otherwise
    the small batches would wreck their ImageNet statistics. Recompile afterwards."""
    prefix = BACKBONES[arch]["top_block"]
    unfrozen = []
    for layer in model.layers:
        if layer.name.startswith(prefix) and not isinstance(layer, L.BatchNormalization) and layer.weights:
            layer.trainable = True
            unfrozen.append(layer.name)
    return unfrozen


# ---------------------------------------------------------------------------------------------- CNN (+ hybrid)
def build_cnn() -> tf.keras.Model:
    """The CNN of the original CNN notebook (same layers), with named layers and the rescaling inside the model
    (the original hybrid notebook divided by 255 twice). Penultimate layer "features" feeds XGBoost."""
    conv = dict(kernel_size=3, padding="same", activation="relu", kernel_initializer="he_normal")
    inputs = L.Input(INPUT_SHAPE, name="image")
    x = L.Rescaling(1.0 / 255, name="rescale")(inputs)
    x = L.Conv2D(16, name="conv1", **conv)(x)
    x = L.MaxPooling2D(name="pool1")(x)
    x = L.Conv2D(32, name="conv2", **conv)(x)
    x = L.MaxPooling2D(name="pool2")(x)
    x = L.Dropout(0.25, name="drop1")(x)
    x = L.Conv2D(64, name="last_conv", **conv)(x)
    x = L.MaxPooling2D(name="pool3")(x)
    x = L.Dropout(0.25, name="drop2")(x)
    x = L.Flatten(name="flatten")(x)
    x = L.Dense(128, activation="relu", kernel_initializer="he_normal", name="dense128")(x)
    x = L.Dense(32, activation="relu", name="features")(x)
    outputs = L.Dense(N_CLASSES, activation="softmax", name="probs")(x)
    return tf.keras.Model(inputs, outputs, name="cnn")


# ---------------------------------------------------------------------------------------------- Grad-CAM access
def conv_and_output_model(model: tf.keras.Model, conv_layer: str, output_layer: str = "logits") -> tf.keras.Model:
    """(conv feature maps, class scores) in one call: what Grad-CAM / Grad-CAM++ need."""
    return tf.keras.Model(model.input, [model.get_layer(conv_layer).output, model.get_layer(output_layer).output])
