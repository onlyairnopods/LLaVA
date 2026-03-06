# LLaVA 代码结构详细分析

## 目录

1. [模型整体架构](#一模型整体架构)
2. [模型结构详细分析](#二模型结构详细分析)
3. [训练过程](#三训练过程)
4. [推理过程](#四推理过程)
5. [论文创新点与代码对应](#五论文创新点与代码对应)
6. [模型参数配置](#六模型参数配置)

---

## 一、模型整体架构

LLaVA是一个**大型语言和视觉助手**，通过视觉指令微调(Vision Instruction Tuning)将视觉编码器与大语言模型结合。

### 1.1 架构图

```
┌─────────────────────────────────────────────────────────────────┐
│                        LLaVA Architecture                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│   ┌──────────────────┐                                          │
│   │   Image Input    │                                          │
│   └────────┬─────────┘                                          │
│            │                                                     │
│            ▼                                                     │
│   ┌──────────────────┐                                          │
│   │  Vision Tower    │ ◄── CLIP ViT (openai/clip-vit-xxx)      │
│   │  (视觉编码器)    │     llava/model/multimodal_encoder/      │
│   └────────┬─────────┘                                          │
│            │ image_features                                      │
│            ▼                                                     │
│   ┌──────────────────┐                                          │
│   │  MM Projector    │ ◄── 论文创新点: MLP投影器                 │
│   │  (多模态投影器)  │     llava/model/multimodal_projector/     │
│   └────────┬─────────┘                                          │
│            │ visual embeddings                                   │
│            ▼                                                     │
│   ┌──────────────────┐                                          │
│   │  LLM (Language   │ ◄── Vicuna/Llama/Mistral                │
│   │   Model)         │     llava/model/language_model/          │
│   │  (语言模型)      │                                          │
│   └──────────────────┘                                          │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 二、模型结构详细分析

### 2.1 核心组件概览

| 组件 | 文件位置 | 说明 |
|------|---------|------|
| LlavaMetaModel | `llava/model/llava_arch.py` | 基础模型类 |
| LlavaMetaForCausalLM | `llava/model/llava_arch.py` | 因果语言模型基类 |
| CLIPVisionTower | `llava/model/multimodal_encoder/clip_encoder.py` | 视觉编码器 |
| build_vision_projector | `llava/model/multimodal_projector/builder.py` | 投影器构建 |
| LlavaLlamaForCausalLM | `llava/model/language_model/llava_llama.py` | LLaVA-Llama模型 |

### 2.2 Vision Tower (视觉编码器)

**文件位置**: `llava/model/multimodal_encoder/clip_encoder.py`

```python
# 第12-45行
class CLIPVisionTower(nn.Module):
    def __init__(self, vision_tower, args, delay_load=False):
        self.is_loaded = False
        self.vision_tower_name = vision_tower
        self.select_layer = args.mm_vision_select_layer  # 论文默认-2
        self.select_feature = getattr(args, 'mm_vision_select_feature', 'patch')

    def load_model(self, device_map=None):
        # 从HuggingFace加载CLIP模型
        self.image_processor = CLIPImageProcessor.from_pretrained(self.vision_tower_name)
        self.vision_tower = CLIPVisionModel.from_pretrained(self.vision_tower_name, device_map=device_map)
        self.vision_tower.requires_grad_(False)

    def feature_select(self, image_forward_outs):
        # 选择特定层的特征
        image_features = image_forward_outs.hidden_states[self.select_layer]
        if self.select_feature == 'patch':
            image_features = image_features[:, 1:]  # 去掉CLS token
        return image_features
```

**关键参数**:
- `select_layer`: 选择CLIP的哪一层特征 (默认-2，即倒数第二层)
- `select_feature`: `'patch'` (去掉CLS) 或 `'cls_patch'`

**CLIP模型参数** (来自HuggingFace config.json):

| 参数 | CLIP ViT-L/14 (224) | CLIP ViT-L/14-336 |
|------|---------------------|-------------------|
| hidden_size | 1024 | 1024 |
| num_attention_heads | 16 | 16 |
| num_hidden_layers | 24 | 24 |
| image_size | 224 | 336 |
| patch_size | 14 | 14 |
| num_patches | 256 | 576 |

### 2.3 MM Projector (多模态投影器)

**文件位置**: `llava/model/multimodal_projector/builder.py`

```python
# 第26-58行
def build_vision_projector(config, delay_load=False, **kwargs):
    projector_type = getattr(config, 'mm_projector_type', 'linear')

    if projector_type == 'linear':
        # 原始LLaVA: 线性投影
        # 输入: CLIP hidden_size (1024)
        # 输出: LLM hidden_size (5120)
        return nn.Linear(config.mm_hidden_size, config.hidden_size)

    mlp_gelu_match = re.match(r'^mlp(\d+)x_gelu$', projector_type)
    if mlp_gelu_match:
        mlp_depth = int(mlp_gelu_match.group(1))
        # LLaVA-1.5: mlp2x_gelu
        # 两层MLP: 1024 -> 5120 -> 5120
        modules = [nn.Linear(config.mm_hidden_size, config.hidden_size)]
        for _ in range(1, mlp_depth):
            modules.append(nn.GELU())
            modules.append(nn.Linear(config.hidden_size, config.hidden_size))
        return nn.Sequential(*modules)
```

**投影器类型与维度**:

| Projector类型 | 输入维度 | 输出维度 | 参数量 |
|--------------|---------|---------|-------|
| linear | 1024 (CLIP) | 5120 (Vicuna) | ~5.2M |
| mlp2x_gelu | 1024 (CLIP) | 5120 (Vicuna) | ~10.5M |

### 2.4 LLM (语言模型)

**文件位置**: `llava/model/language_model/llava_llama.py`

```python
# 第34-48行
class LlavaLlamaForCausalLM(LlamaForCausalLM, LlavaMetaForCausalLM):
    def __init__(self, config):
        super(LlamaForCausalLM, self).__init__(config)
        self.model = LlavaLlamaModel(config)  # 继承LlamaModel + 多模态能力
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, input_ids, images, image_sizes=None, ...):
        # 调用prepare_inputs_labels_for_multimodal处理图像
        (
            input_ids, position_ids, attention_mask,
            past_key_values, inputs_embeds, labels
        ) = self.prepare_inputs_labels_for_multimodal(...)

        return super().forward(...)
```

### 2.5 核心架构类

**文件位置**: `llava/model/llava_arch.py`

#### LlavaMetaModel (第17-83行)

```python
class LlavaMetaModel:
    def __init__(self, config):
        if hasattr(config, "mm_vision_tower"):
            # 延迟加载: 实际加载在initialize_vision_modules中进行
            self.vision_tower = build_vision_tower(config, delay_load=True)
            self.mm_projector = build_vision_projector(config)

            # LLaVA-1.5新增: 图像换行符token
            if 'unpad' in getattr(config, 'mm_patch_merge_type', ''):
                self.image_newline = nn.Parameter(
                    torch.empty(config.hidden_size, dtype=self.dtype)
                )

    def initialize_vision_modules(self, model_args, fsdp=None):
        # 构建视觉编码器
        vision_tower = build_vision_tower(model_args)
        # 构建投影器
        self.mm_projector = build_vision_projector(self.config)
```

#### LlavaMetaForCausalLM - 图像与文本融合 (核心创新)

```python
# 第130-137行 - 编码图像
def encode_images(self, images):
    image_features = self.get_model().get_vision_tower()(images)
    image_features = self.get_model().mm_projector(image_features)
    return image_features

# 第139-280行 - 准备多模态输入 (论文核心创新)
def prepare_inputs_labels_for_multimodal(
    self, input_ids, position_ids, attention_mask, past_key_values, labels,
    images, image_sizes=None
):
    # 1. 图像编码
    image_features = self.encode_images(concat_images)

    # 2. 处理AnyRes (LLaVA-1.5创新: 支持不同分辨率图像)
    if mm_patch_merge_type.startswith('spatial'):
        # 处理多尺度图像块
        num_patch_width, num_patch_height = get_anyres_image_grid_shape(...)

    # 3. 将图像特征插入到文本序列中
    # 替换 <image> token 为图像embedding
```

---

## 三、训练过程

### 3.1 训练流程概览

```
┌─────────────────────────────────────────────────────────────────┐
│                      Training Pipeline                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  Stage 1: Pretraining (LCS-558K)                               │
│  ┌────────────────┐    ┌────────────────┐    ┌───────────────┐  │
│  │ CLIP ViT冻结   │───▶│ 训练MM Projector│───▶│ 冻结LLM      │  │
│  └────────────────┘    └────────────────┘    └───────────────┘  │
│       不更新              可训练               不更新            │
│                                                                  │
│  Stage 2: Finetuning (LLaVA-Instruct-150K)                      │
│  ┌────────────────┐    ┌────────────────┐    ┌───────────────┐  │
│  │ CLIP ViT冻结   │───▶│ 训练MM Projector│───▶│ 微调LLM      │  │
│  └────────────────┘    └────────────────┘    └───────────────┘  │
│       不更新              可训练               可训练 (可选LoRA) │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### 3.2 预训练 (Stage 1)

**命令脚本**: `scripts/v1_5/pretrain.sh`

```bash
#!/bin/bash

deepspeed llava/train/train_mem.py \
    --deepspeed ./scripts/zero2.json \
    --model_name_or_path lmsys/vicuna-13b-v1.5 \
    --version plain \
    --data_path ./playground/data/LLaVA-Pretrain/blip_laion_cc_sbu_558k.json \
    --image_folder ./playground/data/LLaVA-Pretrain/images \
    --vision_tower openai/clip-vit-large-patch14-336 \
    --mm_projector_type mlp2x_gelu \
    --tune_mm_mlp_adapter True \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --bf16 True \
    --output_dir ./checkpoints/llava-v1.5-13b-pretrain \
    --num_train_epochs 1 \
    --per_device_train_batch_size 32 \
    --learning_rate 1e-3 \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --lazy_preprocess True
```

**训练代码关键部分** (`llava/train/train.py`):

```python
# 1. 加载LLM
model = LlavaLlamaForCausalLM.from_pretrained(model_args.model_name_or_path, ...)

# 2. 只训练MM Projector (冻结其他参数)
if model_args.tune_mm_mlp_adapter:
    model.requires_grad_(False)
    for p in model.get_model().mm_projector.parameters():
        p.requires_grad = True

# 3. 初始化视觉模块
model.get_model().initialize_vision_modules(model_args=model_args, fsdp=training_args.fsdp)
```

### 3.3 指令微调 (Stage 2)

**命令脚本**: `scripts/v1_5/finetune.sh`

```bash
deepspeed llava/train/train_mem.py \
    --deepspeed ./scripts/zero3.json \
    --model_name_or_path lmsys/vicuna-13b-v1.5 \
    --version v1 \
    --data_path ./playground/data/llava_v1_5_mix665k.json \
    --image_folder ./playground/data \
    --vision_tower openai/clip-vit-large-patch14-336 \
    --pretrain_mm_mlp_adapter ./checkpoints/llava-v1.5-13b-pretrain/mm_projector.bin \
    --mm_projector_type mlp2x_gelu \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --image_aspect_ratio pad \
    --bf16 True \
    --learning_rate 2e-5 \
    --lora_enable True  # 可选LoRA
```

### 3.4 数据预处理

**文件位置**: `llava/train/train.py`

#### LazySupervisedDataset (第450-530行)

```python
class LazySupervisedDataset(Dataset):
    def __getitem__(self, i):
        # 1. 加载图像
        image = Image.open(os.path.join(image_folder, image_file)).convert('RGB')

        # 2. 图像预处理 (支持两种模式)
        if self.data_args.image_aspect_ratio == 'pad':
            # 扩展到正方形 (LLaVA-1.5)
            image = expand2square(image, tuple(...))
        image = processor.preprocess(image, return_tensors='pt')['pixel_values'][0]

        # 3. 文本预处理
        sources = preprocess_multimodal(...)  # 插入<image> token
        data_dict = preprocess(...)            # tokenize + mask标签
```

#### preprocess 函数 - Mask人类输入

```python
def preprocess(sources, tokenizer, has_image=False):
    """
    1. 添加speaker信号 '### '
    2. 拼接对话
    3. Tokenize
    4. Mask人类输入 (只训练AI回复)
    """
    # Mask目标: 人类问题设为IGNORE_INDEX (-100)
    # 只训练Assistant的回答
```

### 3.5 训练参数配置

**文件位置**: `llava/train/train.py` 第53-100行

```python
@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="facebook/opt-125m")
    version: Optional[str] = field(default="v0")
    freeze_backbone: bool = field(default=False)
    tune_mm_mlp_adapter: bool = field(default=False)
    vision_tower: Optional[str] = field(default=None)
    mm_vision_select_layer: Optional[int] = field(default=-1)
    pretrain_mm_mlp_adapter: Optional[str] = field(default=None)
    mm_projector_type: Optional[str] = field(default='linear')
    mm_use_im_start_end: bool = field(default=False)
    mm_use_im_patch_token: bool = field(default=True)
    mm_patch_merge_type: Optional[str] = field(default='flat')
    mm_vision_select_feature: Optional[str] = field(default="patch")

@dataclass
class DataArguments:
    data_path: str = field(default=None)
    lazy_preprocess: bool = False
    is_multimodal: bool = False
    image_folder: Optional[str] = field(default=None)
    image_aspect_ratio: str = 'square'

@dataclass
class TrainingArguments(transformers.TrainingArguments):
    optim: str = "adamw_torch"
    lora_enable: bool = False
    lora_r: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    bits: int = 16
    double_quant: bool = True
    quant_type: str = "nf4"
    mm_projector_lr: Optional[float] = None
    group_by_modality_length: bool = field(default=False)
```

---

## 四、推理过程

### 4.1 推理流程

```
┌─────────────────────────────────────────────────────────────────┐
│                      Inference Pipeline                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│   1. 加载模型                                                    │
│      llava/model/builder.py::load_pretrained_model()            │
│                                                                  │
│   2. 加载图像                                                    │
│      llava/serve/cli.py::load_image()                          │
│                                                                  │
│   3. 图像预处理                                                 │
│      llava/mm_utils.py::process_images()                        │
│      └── 支持 pad / anyres 两种模式                             │
│                                                                  │
│   4. 构造Prompt                                                  │
│      llava/conversation.py::Conversation.get_prompt()           │
│      └── <image> + 用户问题                                     │
│                                                                  │
│   5. Tokenize                                                   │
│      llava/mm_utils.py::tokenizer_image_token()                │
│      └── <image> token -> IMAGE_TOKEN_INDEX (-200)             │
│                                                                  │
│   6. 生成                                                        │
│      llava_llama.py::LlavaLlamaForCausalLM.generate()          │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### 4.2 推理代码详解

#### 4.2.1 模型加载

**文件位置**: `llava/model/builder.py`

```python
def load_pretrained_model(model_path, model_base, model_name, ...):
    # 检测是否为LLaVA模型
    if 'llava' in model_name.lower():
        if 'lora' in model_name.lower():
            # 加载LoRA权重并合并
            model = LlavaLlamaForCausalLM.from_pretrained(model_base, ...)
            model = PeftModel.from_pretrained(model, model_path)
            model = model.merge_and_unload()
        else:
            # 直接加载完整权重
            model = LlavaLlamaForCausalLM.from_pretrained(model_path, ...)

    # 加载Vision Tower
    vision_tower = model.get_vision_tower()
    vision_tower.load_model(device_map=device_map)
```

#### 4.2.2 图像处理 - AnyRes (LLaVA-1.5创新)

**文件位置**: `llava/mm_utils.py`

```python
def process_anyres_image(image, processor, grid_pinpoints):
    """
    1. 选择最佳分辨率
    2. Resize + Pad
    3. 分割成多个patch
    4. 组合原图 + patches
    """
    best_resolution = select_best_resolution(image.size, possible_resolutions)
    image_padded = resize_and_pad_image(image, best_resolution)
    patches = divide_to_patches(image_padded, processor.crop_size['height'])

    # 组合: [原图, patch1, patch2, ...]
    image_patches = [image_original_resize] + patches
    return torch.stack(image_patches, dim=0)
```

#### 4.2.3 生成过程

**文件位置**: `llava/model/language_model/llava_llama.py`

```python
@torch.no_grad()
def generate(self, inputs, images, image_sizes=None, **kwargs):
    # 1. 准备多模态输入 (核心!)
    (
        inputs, position_ids, attention_mask, _,
        inputs_embeds,  # 包含图像特征的embeddings
        _
    ) = self.prepare_inputs_labels_for_multimodal(...)

    # 2. 调用父类生成
    return super().generate(
        position_ids=position_ids,
        attention_mask=attention_mask,
        inputs_embeds=inputs_embeds,
        **kwargs
    )
```

### 4.3 推理CLI使用

**文件位置**: `llava/serve/cli.py`

```bash
# 使用示例
python -m llava.serve.cli \
    --model-path liuhaotian/llava-v1.5-7b \
    --image-file ./example.jpg \
    --device cuda
```

---

## 五、论文创新点与代码对应

| 论文创新点 | 代码位置 | 说明 |
|-----------|---------|------|
| **视觉指令微调** | `llava/train/train.py` | 两阶段训练流程 (预训练+微调) |
| **MLP投影器** | `llava/model/multimodal_projector/builder.py` | LLaVA-1.5使用mlp2x_gelu |
| **AnyRes** | `llava/mm_utils.py::process_anyres_image` | 支持任意分辨率图像 |
| **图像特征选择** | `llava/model/multimodal_encoder/clip_encoder.py::feature_select` | 选择倒数第二层特征 |
| **图像token处理** | `llava/model/llava_arch.py::prepare_inputs_labels_for_multimodal` | 将图像embedding插入文本序列 |
| **对话模板** | `llava/conversation.py` | 支持多种对话格式 |

---

## 六、模型参数配置

### 6.1 参数配置位置总览

```
┌─────────────────────────────────────────────────────────────────┐
│                    模型参数配置层级                              │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  第1层: 训练脚本参数 (shell命令)                                 │
│         scripts/v1_5/pretrain.sh, finetune.sh                   │
│                     │                                            │
│                     ▼                                            │
│  第2层: ModelArguments/DataArguments 定义                        │
│         llava/train/train.py (第53-100行)                        │
│                     │                                            │
│                     ▼                                            │
│  第3层: HuggingFace 预训练模型配置 (config.json)                 │
│         从 Vicuna/LLAMA 的 config.json 和 CLIP 的 config.json   │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### 6.2 LLM (语言模型) 参数

**配置位置**: 训练脚本中指定

```bash
--model_name_or_path lmsys/vicuna-13b-v1.5
```

**参数来源**: Vicuna-13B-v1.5 的 `config.json` (来自 HuggingFace)

| 参数 | 值 | 来源 |
|------|-----|------|
| hidden_size | 5120 | Vicuna config.json |
| num_attention_heads | 40 | Vicuna config.json |
| num_hidden_layers | 40 | Vicuna config.json |
| intermediate_size | 13824 | Vicuna config.json |
| vocab_size | 32000 | Vicuna config.json |

### 6.3 Vision Tower (CLIP视觉编码器) 参数

**配置位置**: 训练脚本中指定

```bash
--vision_tower openai/clip-vit-large-patch14-336
--mm_vision_select_layer -2
```

**代码定义位置**: `llava/model/multimodal_encoder/clip_encoder.py`

```python
class CLIPVisionTower(nn.Module):
    def __init__(self, vision_tower, args, delay_load=False):
        self.vision_tower_name = vision_tower  # openai/clip-vit-large-patch14-336
        self.select_layer = args.mm_vision_select_layer  # -2 (倒数第二层)
```

### 6.4 MM Projector (多模态投影器) 参数

**配置位置**: 训练脚本中指定

```bash
--mm_projector_type mlp2x_gelu  # LLaVA-1.5
--mm_projector_type linear       # 原始LLaVA
```

### 6.5 关键配置文件汇总

| 参数 | 设置位置 | 实际值 |
|------|---------|-------|
| **LLM模型** | `--model_name_or_path` | `lmsys/vicuna-13b-v1.5` |
| **CLIP模型** | `--vision_tower` | `openai/clip-vit-large-patch14-336` |
| **CLIP特征层** | `--mm_vision_select_layer` | `-2` (倒数第二层) |
| **投影器类型** | `--mm_projector_type` | `mlp2x_gelu` (LLaVA-1.5) / `linear` (原始) |
| **图像比例** | `--image_aspect_ratio` | `pad` (LLaVA-1.5) / `square` (原始) |
| **序列长度** | `--model_max_length` | `2048` |

---

## 七、关键文件索引

| 功能 | 文件路径 |
|------|---------|
| 模型架构核心 | `llava/model/llava_arch.py` |
| LLaVA-Llama模型 | `llava/model/language_model/llava_llama.py` |
| Vision Tower | `llava/model/multimodal_encoder/clip_encoder.py` |
| MM Projector | `llava/model/multimodal_projector/builder.py` |
| 模型加载 | `llava/model/builder.py` |
| 训练入口 | `llava/train/train.py` |
| 数据集处理 | `llava/train/train.py::LazySupervisedDataset` |
| 图像处理工具 | `llava/mm_utils.py` |
| 对话模板 | `llava/conversation.py` |
| 推理CLI | `llava/serve/cli.py` |
| 常量定义 | `llava/constants.py` |
| 预训练脚本 | `scripts/v1_5/pretrain.sh` |
| 微调脚本 | `scripts/v1_5/finetune.sh` |

---

## 八、版本演进

### LLaVA 原始版
- 投影器: `linear`
- 图像分辨率: 224x224
- 特征层: 最后一层

### LLaVA-1.5
- 投影器: `mlp2x_gelu` (两层MLP + GELU)
- 图像分辨率: 336x336 (或更高)
- 特征层: 倒数第二层
- 图像处理: `pad` (扩展到正方形) 或 `anyres` (多尺度)
