# Text-to-SQL 项目优化报告

## 1. 本轮目标

本轮以稳定性和可复现性为主线，重点提升模型评估链路、配置可维护性和生成质量的后处理一致性。改造内容覆盖训练配置、推理逻辑、评估脚本和文档说明。

## 2. 关键修复

### 2.1 评估脚本修复
- 修复了 src/run_quick_eval.py 中样本循环缺失问题，确保 for line in f 会正确读取评测样本
- 修正了 defaultdict(lambda: int({...})) 的错误写法，避免 TypeError
- 删除了未使用的导入项，减少噪音和静态检查错误

### 2.2 兼容性升级
- 统一将 torch_dtype= 改为 dtype=，符合当前 Transformers / PyTorch 组合下的最佳实践
- 保持多个推理脚本与训练脚本的行为一致，减少错误率

### 2.3 配置升级
- 新增 V4 配置：rank=32，7 个目标模块，dropout=0.14
- 有助于在保持轻量量化训练的前提下提升复杂 SQL 的生成质量

### 2.4 推理增强
- 新增 normalize_sql_for_execution()，专门处理执行一致性比较时的 SQL 归一化
- 新增 predict_with_self_consistency()，通过多候选投票提升稳定性
- 集中化 load_model / generate_sql 逻辑，降低重复代码噪音

## 3. 新增脚本

- src/execution_eval_self_consistency.py：基于真实数据库的自一致性评估
- scripts/run_eval_self_consistency.sh：快速启动自一致性评估

## 4. 文档更新

- 增加配置演进说明
- 增加项目总体运行入口说明
- 说明 V4 与自一致性策略面向的使用场景

## 5. 建议后续动作

1. 先用 V4 配置完成对照实验
2. 对比 EM / NM / EX 与自一致性 EX 的提升幅度
3. 若复杂查询占比增加，可适度调小 dropout 或降低 LR
4. 将实时评估结果写入输出目录，便于追踪趋势
