# DDXPlus 贝叶斯诊断实验

人工智能导论第 4 章实验。网络用一个四分类疾病节点和 16 个二元证据节点，覆盖胃食管反流病、心包炎、稳定型心绞痛与不稳定型心绞痛。程序仅用于教学，不构成医疗建议或临床决策依据。

## 运行

本项目使用 Python 3.9+ 标准库。随项目提供 CPT 参数和 10 个合成测试案例，运行时无需原始 CSV。

```sh
python3 app.py
# 浏览器打开 http://127.0.0.1:8765
python3 infer.py --case 48
python3 infer.py --case 211
python3 infer.py --case 211 --evidence E_14=0
```

界面中选择“未知”会对该节点求和。选择“否”会使用 CPT 的 0 列。命令行省略一个证据即表示未知。网页和命令行共享同一推理函数。

## 重训和评估

将 DDXPlus 官方训练、测试 CSV 分别放为 `train.csv`、`test.csv`，与 `release_evidences.json` 放进同一目录，然后运行：

```sh
python3 train.py /path/to/ddxplus-raw
```

训练仅用训练集。按训练集互信息分别选择 12 项症状和 4 项既往史/风险因素，CPT 使用加一平滑。生成的 `model.json` 记录图结构、取值域、计数和 CPT，`results.json` 记录两种观测协议的测试矩阵与演示病例。病例编号是 `test.csv` 中的数据记录序号，从 1 起算，排除表头。

正证据协议只输入列出的阳性项。编码全量协议将未列出的所选二元项编码为 0，用于比较缺失处理对结果的影响。其他病种、年龄、性别和参考鉴别诊断排序未纳入模型输入。

## 来源

- [人工智能导论第 4 章讲义](https://github.com/Interstellar6/AIIntroduceCourse/blob/main/ch4-kr/index.html)
- [课程 Playground 源码](https://github.com/Interstellar6/AIIntroduceCourse/blob/main/ch4-kr/playground.html)
- [DDXPlus 官方项目](https://mila-iqia.github.io/ddxplus/)；Fansi Tchango 等，NeurIPS 2022。合成数据依据 CC BY 许可发布。本项目提供训练统计与少量合成案例的派生结果。
