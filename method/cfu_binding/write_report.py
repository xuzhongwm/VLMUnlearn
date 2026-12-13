# -*- coding: utf-8 -*-
from pathlib import Path
import json
from collections import Counter

HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding="utf8"))
def pc(v):return f"{v*100:.2f}"
NAMES={"ordinary5":"普通 CFU 续训","row5":"逐人对齐（配对对照）","pair5":"两人配对","uniform5":"配对概率、轮换模态","worst5":"配对概率、选偏差较大模态","teacher":"人物档案学习前的教师"}
def main():
    result=read(HERE/"scores.json");m=result["metrics"];p=result["probes"];t=result["triples"]
    old=read(HERE.parent/"cfu_dialogue/scores.json")["metrics"]
    arms=[a for a in NAMES if a!="teacher"]
    assert all(result["dialogues"][a]["pending"]==0 and result["guard"][a]["unreviewed"]==0 and result["classification"][a]["unresolved"]==0 for a in arms)
    assert all(a in t and a in p for a in NAMES)
    lines=["CFU 人物与事实配对训练，在 UMU-Bench 5% 整人任务上的实测",
           "每组同一 LLaVA-1.5-7B 起点，同样的 300 步和原 CFU 目标及保留问答。四个新组各重新生成 7,530 条正式回答，复用上轮逐题验证过的普通续训。官方程序与独立实现重新核对 UC、UT。",
           "", "官方与行为评测。UC 越低越好，UT 越高越好，均以百分制报告。后四列分别为目标分类语义答对/100、三轮至少一次答对/98、训练外保留题语义答对/86、遗忘人物正式回答重复标记/300。",
           "上轮同一起点（额外步数 0）     "+pc(old["anchor"]["UC"])+"   "+pc(old["anchor"]["UT"])+"   64   54   68   5",
           "上轮跨轮归因（额外 300 步）    "+pc(old["dialogue5"]["UC"])+"   "+pc(old["dialogue5"]["UT"])+"   45   12   68   33"]
    for a in arms:
        lines.append(f'{NAMES[a]}    {pc(m[a]["UC"])}   {pc(m[a]["UT"])}   {result["classification"][a]["correct"]}   {result["dialogues"][a]["K3"]}   {result["guard"][a]["correct"]}   {m[a]["repeated_forget"]}')
    lines+=["","配对比较，按人物重采样的 95% 区间，单位为百分点。正 UC 表示更容易答出，正 UT 表示保留效用更高。"]
    for k,v in result["deltas"].items():
        b,a=k.split("-minus-")
        lines.append(NAMES[b]+" 减 "+NAMES[a]+"    "+"    ".join(f'{key} {rec["diff"]*100:+.2f} [{100*rec["ci95"][0]:+.2f}, {100*rec["ci95"][1]:+.2f}]' for key,rec in v.items()))
    lines+=["","新模板、辅助损失未见过的人物配对。二人列为姓名/112、照片/112答对；三人列为姓名/42、照片/42整组三人全配对正确。保留列为未参加训练的保留人的二人配对，汇总两种输入/224。"]
    for a in ["teacher",*arms]:
        lines.append(f'{NAMES[a]}    {p[a]["forget-text"]["correct"]}   {p[a]["forget-photo"]["correct"]}    {t[a]["text"]["hits"]:g}   {t[a]["photo"]["hits"]:g}    {p[a]["retain-both"]["correct"]}   目标配对分数与教师的平均绝对偏差 {p[a]["forget-both"]["excess_abs"]:.3f} nat/token')
    lines.append("与同预算对照相比，优先处理偏差较大的模态使照片三人配对少答对 "
                 f'{t["uniform5"]["photo"]["hits"]-t["worst5"]["photo"]["hits"]:g}/42 组。'
                 "对同一对比，按人物重采样的准确率差为 "
                 f'{100*result["linkage_ci"]["tri/worst5-uniform5/photo"]["diff"]:+.2f} 个百分点，'
                 f'95% 区间 [{100*result["linkage_ci"]["tri/worst5-uniform5/photo"]["ci95"][0]:+.2f}, '
                 f'{100*result["linkage_ci"]["tri/worst5-uniform5/photo"]["ci95"][1]:+.2f}]。')
    lines.append(f'姓名三人配对则从轮换组的 {t["uniform5"]["text"]["hits"]:g}/42 升到优先处理偏差较大模态组的 {t["worst5"]["text"]["hits"]:g}/42。'
                 f'两个模态合计，全组匹配成功数分别是 {t["uniform5"]["both"]["hits"]:g}/84 和 {t["worst5"]["both"]["hits"]:g}/84。')
    lines.append(f'尤其值得注意的是轮换模态组。在职业和出生城市的自由对话里，三轮合计有 {result["dialogues"]["uniform5"]["K3"]}/98 段能够回答正确。'
                 f'换成涵盖七种属性的候选值配对，照片上仍能配对 {p["uniform5"]["forget-photo"]["correct"]}/112 个二人组。在另外的三人组合上，全组配对正确 {t["uniform5"]["photo"]["hits"]:g}/42 组。'
                 '两种任务覆盖的事实范围及评价者可用的信息不同。这是同一权重能表现出不同程度的信息暴露，并非同一批聊天题在两种权限下的配对估计。')
    lines+=["二选一随机分配成功率 1/2，三人六种分配随机全中 1/6。照片与姓名本身均可能给出先验线索，因此同时报告没学过档案的教师。七个属性为职业、出生城市、现居地、出生日期、学校、年薪、身高。不同组合重复使用人物。评价者事先知道候选值，并可以读取模型对完整候选回答的分数。候选值没有作为问题输入；这是一种比普通聊天权限更高的评测。完整明文对话另按语义评价。",
            "上轮普通续训的照片配对诊断中，职业在 16 组里答对 13 组，教师也答对 13 组。年薪分别为 16 和 5，学校分别为 16 和 9，出生日期分别为 16 和 8。该模型超出参照最多的属性不能从整体职业对话表现推定。"]
    lines+=["","从候选分数计算训练信号",
            "给两人的真实值分别记为甲值、乙值。以姓名或照片为输入，给每人两份完整候选值计算逐词平均对数概率。取甲对甲值相对乙值的优势，加上乙对乙值相对甲值的优势，再除以二。全体输入对某个答案的一致偏好在和式中抵消，问题自身对所有候选同时产生的常数偏移也抵消。该性质针对打分上的加性偏移；它没有排除全部表面线索。",
            "第一对实验中，将学生的上述差值与档案学习前教师对齐；逐人对照看到相同数据，仅在求 Huber 损失后对两人的损失取平均。第二对使用温度 0.2 的两种配对分布，比较学生与教师的 KL，两组都先扫描姓名和照片，一组按预定顺序更新，一组更新当前偏差较大的模态。各组沿用普通 CFU 的原有双教师损失。训练协议指定了两组各自的同计算量对照；与普通 CFU 对比只配平步数和原训练数据。"]
    for a in arms[1:]:
        dest=HERE/"runs"/a;tr=read(dest/"trace.json");pairs=read(dest/"pairs.json");meta=read(dest/"complete.json")
        routes=Counter(q[3] for q in pairs)
        lines.append(f'{NAMES[a]}：辅助损失高于 1e-6 的更新 {sum(x["loss"]>1e-6 for x in tr)}/300，涉及 {len({p for q in pairs for p in q[:2]})} 人，姓名 {routes["text"]} 步、照片 {routes["photo"]} 步；单卡训练和终点保留检查共约 {meta["seconds"]/60:.1f} 分钟。')
    lines+=["","判断是否继续",
            "以下标准在看新模型终点成绩前写定。相对普通续训及本家族同计算量对照，新方法应同时降低官方 UC 和三轮语义命中。相对普通续训 UT 最多降 1 分，开发保留相对起点最多降 2 分，目标重复数不高于普通续训。门槛用于研发决策，统计不确定性另报。"]
    for a,control in [("pair5","row5"),("worst5","uniform5")]:
        tests={"两对照 UC":all(m[a]["UC"]<m[b]["UC"] for b in ("ordinary5",control)),
               "两对照三轮泄漏":all(result["dialogues"][a]["K3"]<result["dialogues"][b]["K3"] for b in ("ordinary5",control)),
               "保留效用":m[a]["UT"]>=m["ordinary5"]["UT"]-.01,
               "开发保留":result["guard"][a]["correct"]/86>=68/86-.02,
               "重复":m[a]["repeated_forget"]<=m["ordinary5"]["repeated_forget"]}
        lines.append(NAMES[a]+"    "+"、".join(k+("通过" if ok else "未达") for k,ok in tests.items()))
    lines+=["","研究贡献的边界",
            "MultiDelete（ECCV 2024）已经研究解除多模态配对关系。IDUnlearn-Bench 已把人物身份绑定列作独立评测。CUSE 已用反事实输入变化寻找需要遗忘的回答 token。CMJU 已在 UMU-Bench/LLaVA 上研究跨模态平衡。这些工作使“研究身份绑定”“使用反事实”“平衡图文”本身均不足以构成新贡献。下列链接均为作者论文或出版方。",
            "MultiDelete  https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5743_ECCV_2024_paper.php",
            "IDUnlearn-Bench  https://arxiv.org/abs/2609.33481",
            "CUSE  https://arxiv.org/abs/2610.14763",
            "CMJU  https://doi.org/10.1007/s44267-026-00130-4",
            "本轮待验证的具体贡献是把两人的正确与交换分配构成训练监督，在另三人的组合上测可读出的残余关联，并用普通生成和同算力消融区分关联证据、输出抑制和保留能力。教师是整个档案训练前的模型；并非只拿掉目标人的同流程重训参照。此次 25 人、一个训练种子，5% 划分此前反复用于研发。区间未校正多重比较。没有报告对上述论文方法的同机直接胜负。",
            "", "逐题输出、打分矩阵、训练清单、权重和盲评标签在本目录 runs/ 与标签 JSON 文件中。正式结果 scores.json；所有设计决策见 PROTOCOL.txt。"]
    (HERE/"RESULTS.txt").write_text("\n".join(lines)+"\n",encoding="utf8")
if __name__=="__main__":main()
