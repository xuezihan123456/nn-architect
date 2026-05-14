import type { LayerType } from "../types";

type BlockTextKey =
  | "convBnRelu"
  | "resnetBasicBlock"
  | "vggBlock"
  | "classifierHead";

export const APP_TEXT = {
  title: "神经网络架构台",
  subtitle: "可视化搭建、校验并导出网络结构",
  listView: "列表视图",
  visualView: "全息视图",
  inputShape: "输入形状",
  layerCount: "层数",
  errorCount: "异常",
  importJson: "导入 JSON",
  exportJson: "导出 JSON",
  exportPyTorch: "导出 PyTorch",
  undo: "撤销",
  redo: "重做",
} as const;

export const DAG_TEXT = {
  edgeMode: "连线模式",
  edgeModeExit: "退出连线",
  selectSource: "请点击源节点",
  selectTarget: "请点击目标节点",
  edgeHint: "点击节点开始连线，Esc取消",
  deleteEdge: "删除连线",
  noEdges: "无线连",
  edgeCount: "连线数",
} as const;

export const FRAMEWORK_TEXT = {
  pytorch: "PyTorch",
  tensorflow: "TensorFlow / Keras",
  selectFramework: "选择框架",
} as const;

export const AI_TEXT = {
  title: "AI 架构推荐",
  placeholder: "描述你想要搭建的网络...",
  recommend: "AI 推荐",
  presets: "预设示例",
  apply: "应用架构",
  layerCount: "层数",
  thinking: "分析中...",
} as const;

export const COMPLEXITY_TEXT = {
  sectionTitle: "复杂度分析",
  totalParams: "总参数量",
  totalFLOPs: "总计算量",
  totalMemory: "估算内存",
  params: "参数量",
  flops: "FLOPs",
  memory: "内存",
} as const;

export const SUGGEST_TEXT = {
  title: "智能推荐",
  apply: "应用推荐",
  noSuggestion: "暂无推荐",
} as const;

export const DIAGNOSTIC_TEXT = {
  title: "网络诊断",
  error: "错误",
  warning: "警告",
  info: "信息",
  noIssues: "无问题",
  runDiag: "运行诊断",
} as const;

export const INFERENCE_TEXT = {
  title: "推理部署",
  exportScript: "导出推理脚本",
  description: "生成包含预处理、推理、ONNX导出的完整脚本",
} as const;

export const TUTORIAL_TEXT = {
  title: "交互教程",
  start: "开始学习",
  next: "下一步",
  prev: "上一步",
  finish: "完成",
  skip: "跳过",
} as const;

export const TEMPLATE_TEXT = {
  title: "模板市场",
  apply: "使用模板",
  preview: "预览",
} as const;

export const PARAM_FIELD_LABELS: Record<string, string> = {
  in_channels: "输入通道数",
  out_channels: "输出通道数",
  kernel_size: "卷积核大小",
  stride: "步幅",
  padding: "填充",
  output_padding: "输出填充",
  depth_multiplier: "深度倍增",
  in_features: "输入特征数",
  out_features: "输出特征数",
  output_size: "输出尺寸",
  num_features: "特征数量",
  num_groups: "分组数量",
  num_channels: "通道数量",
  normalized_shape: "归一化形状",
  eps: "数值稳定项",
  start_dim: "起始维度",
  end_dim: "结束维度",
  target_shape: "目标形状",
  embed_dim: "嵌入维度",
  num_heads: "头数量",
  dropout: "失活比例",
  p: "失活概率",
  vocab_size: "词表大小",
  max_len: "最大长度",
  input_size: "输入维度",
  hidden_size: "隐藏维度",
  num_layers: "层数",
  bidirectional: "双向",
  batch_first: "Batch 优先",
  num_branches: "分支数量",
  mode: "合并方式",
  dim: "拼接维度",
};

const layerMeta: Record<
  LayerType,
  { displayName: string; description: string; visualLabel: string }
> = {
  Conv2d: {
    displayName: "二维卷积",
    description: "提取二维空间特征的卷积层",
    visualLabel: "二维卷积",
  },
  ConvTranspose2d: {
    displayName: "二维转置卷积",
    description: "用于上采样的二维转置卷积层",
    visualLabel: "转置卷积",
  },
  Conv1d: {
    displayName: "一维卷积",
    description: "提取序列或时域局部特征的一维卷积层",
    visualLabel: "一维卷积",
  },
  ConvTranspose1d: {
    displayName: "一维转置卷积",
    description: "用于序列上采样的一维转置卷积层",
    visualLabel: "一维转置",
  },
  DepthwiseConv2d: {
    displayName: "深度卷积",
    description: "按通道分组的轻量二维卷积层",
    visualLabel: "深度卷积",
  },
  SeparableConv2d: {
    displayName: "可分离卷积",
    description: "深度卷积加逐点卷积的轻量卷积层",
    visualLabel: "可分离卷积",
  },
  Linear: {
    displayName: "全连接",
    description: "进行线性映射的全连接层",
    visualLabel: "全连接",
  },
  MaxPool2d: {
    displayName: "最大池化",
    description: "压缩空间尺寸的最大池化层",
    visualLabel: "最大池化",
  },
  AvgPool2d: {
    displayName: "平均池化",
    description: "压缩空间尺寸的平均池化层",
    visualLabel: "平均池化",
  },
  GlobalAvgPool2d: {
    displayName: "全局平均池化",
    description: "将每个通道汇聚到 1x1 的全局平均池化层",
    visualLabel: "全局池化",
  },
  AdaptiveAvgPool2d: {
    displayName: "自适应均值池化",
    description: "输出固定空间尺寸的均值池化层",
    visualLabel: "自适应池化",
  },
  BatchNorm2d: {
    displayName: "批归一化",
    description: "稳定特征分布的二维归一化层",
    visualLabel: "批归一化",
  },
  GroupNorm: {
    displayName: "组归一化",
    description: "按通道组归一化的层",
    visualLabel: "组归一化",
  },
  LayerNorm: {
    displayName: "层归一化",
    description: "按末尾维度归一化的层",
    visualLabel: "层归一化",
  },
  Flatten: {
    displayName: "展平",
    description: "将多维张量展平成低维结构",
    visualLabel: "展平",
  },
  Reshape: {
    displayName: "重塑形状",
    description: "按目标维度重排张量形状",
    visualLabel: "重塑",
  },
  MultiHeadAttention: {
    displayName: "多头注意力",
    description: "建模序列关系的多头注意力层",
    visualLabel: "多头注意力",
  },
  ReLU: {
    displayName: "ReLU 激活",
    description: "常用的非线性激活函数",
    visualLabel: "ReLU",
  },
  GELU: {
    displayName: "GELU 激活",
    description: "Transformer 中常用的平滑激活函数",
    visualLabel: "GELU",
  },
  SiLU: {
    displayName: "SiLU 激活",
    description: "也称 Swish 的平滑激活函数",
    visualLabel: "SiLU",
  },
  Sigmoid: {
    displayName: "Sigmoid 激活",
    description: "将数值压缩到 0 到 1 的激活函数",
    visualLabel: "Sigmoid",
  },
  Tanh: {
    displayName: "Tanh 激活",
    description: "将数值压缩到 -1 到 1 的激活函数",
    visualLabel: "Tanh",
  },
  Dropout: {
    displayName: "随机失活",
    description: "用于正则化的随机失活层",
    visualLabel: "随机失活",
  },
  Embedding: {
    displayName: "嵌入",
    description: "将 token 索引映射到连续向量",
    visualLabel: "嵌入",
  },
  PositionalEncoding: {
    displayName: "位置编码",
    description: "为序列特征加入位置信息",
    visualLabel: "位置编码",
  },
  LSTM: {
    displayName: "LSTM",
    description: "长短期记忆循环网络层",
    visualLabel: "LSTM",
  },
  GRU: {
    displayName: "GRU",
    description: "门控循环单元层",
    visualLabel: "GRU",
  },
  RNN: {
    displayName: "RNN",
    description: "基础循环网络层",
    visualLabel: "RNN",
  },
  Split: {
    displayName: "分支拆分",
    description: "将一个张量复制到多个分支",
    visualLabel: "分支拆分",
  },
  Merge: {
    displayName: "分支合并",
    description: "将多个分支合并成一个张量",
    visualLabel: "分支合并",
  },
  ResidualAdd: {
    displayName: "残差相加",
    description: "将残差分支按元素相加",
    visualLabel: "残差相加",
  },
};

const blockMeta: Record<BlockTextKey, { name: string; description: string }> = {
  convBnRelu: {
    name: "卷积归一化激活块",
    description: "基础卷积块：卷积、批归一化与 ReLU",
  },
  resnetBasicBlock: {
    name: "ResNet 基础块",
    description: "两个 3x3 卷积与归一化组成的残差块",
  },
  vggBlock: {
    name: "VGG 块",
    description: "两段卷积归一化激活后接最大池化",
  },
  classifierHead: {
    name: "分类头",
    description: "自适应池化、展平和最终线性分类器",
  },
};

export function getLayerDisplayMeta(layerType: LayerType) {
  const { displayName, description } = layerMeta[layerType];
  return { displayName, description };
}

export function getLayerVisualLabel(layerType: LayerType) {
  return layerMeta[layerType].visualLabel;
}

export function getBlockTemplateMeta(key: BlockTextKey) {
  return blockMeta[key];
}
