# 配置说明

## 版本演进

### v1 / v2
- 初始 QLoRA 配置，LoRA rank=16，dropout=0.15
- 重点关注训练稳定性与低显存需求

### v3
- 继续放大优先级：增强正则化、增加 checkpoint 频率
- 评估流程中补充了更稳定的输出格式与统计逻辑

### v4
- 面向更强的结构复杂度和更高质量 SQL 生成
- LoRA rank 提升到 32，覆盖 7 个目标模块
- dropout 调整为 0.14，以平衡表达能力与泛化能力
- 推荐使用 configs/train_config_v4.yaml 作为新一轮实验基线

## 推荐配置

```yaml
lora:
  rank: 32
  alpha: 64
  dropout: 0.14
  target_modules:
    - q_proj
    - k_proj
    - v_proj
    - o_proj
    - up_proj
    - down_proj
    - gate_proj
```

## 实验建议

1. 先用 v4 配置跑一轮对照实验
2. 若过拟合明显，可降低 learning rate 或调小 alpha
3. 在执行精度评估时同时参考 EM / NM / EX
4. 对复杂 SQL 用自一致性投票增强候选选择
