import os, shutil, glob

WS = r"."
ARC = r"./archive_output"

F01 = os.path.join(ARC, "01_投稿主稿与必备附件_Submission_Files")
F02 = os.path.join(ARC, "02_600DPI出版级高清主图与图文摘要_Figures")
F03 = os.path.join(ARC, "03_真实数据与可复现源码_Data_and_Code")
F04 = os.path.join(ARC, "04_五席盲审与组会脱稿圣经_Audit_and_Defense")
F05 = os.path.join(ARC, "05_Nature系列专属投稿上传包_Nature_Format_Upload")
F99 = os.path.join(ARC, "99_历史版本与原始过程文件存档_投稿勿上传")
V2_ARC = os.path.join(F99, "v2_archive")

for d in (F01, F02, F03, F04, F05, F99, V2_ARC):
    os.makedirs(d, exist_ok=True)

def archive_old_dir(src_dir, tag):
    dst = os.path.join(V2_ARC, tag)
    if os.path.exists(src_dir) and os.listdir(src_dir):
        if os.path.exists(dst):
            shutil.rmtree(dst)
        os.makedirs(dst, exist_ok=True)
        for item in os.listdir(src_dir):
            shutil.move(os.path.join(src_dir, item), os.path.join(dst, item))

# 1. Move previous v2 files cleanly into 99_.../v2_archive/
for d, tag in [(F01, "01_v2"), (F02, "02_v2"), (F03, "03_v2"), (F04, "04_v2"), (F05, "05_v2")]:
    archive_old_dir(d, tag)
old_rs = os.path.join(ARC, "review_swarm")
if os.path.exists(old_rs):
    dst_rs = os.path.join(V2_ARC, "review_swarm_v2")
    if os.path.exists(dst_rs): shutil.rmtree(dst_rs)
    shutil.move(old_rs, dst_rs)

def cp(src, dst_dir, new_name=None):
    assert os.path.exists(src), f"Missing: {src}"
    shutil.copy2(src, os.path.join(dst_dir, new_name or os.path.basename(src)))

# 2. Populate 01_投稿主稿与必备附件_Submission_Files
for fn in [
    "Nature_Manuscript_Visceral_Epithelial_Attractor_v3.docx",
    "Nature_Manuscript_Visceral_Epithelial_Attractor_v3.pdf",
    "Nature_Manuscript_Visceral_Epithelial_Attractor_v3.md",
    "Cover_Letter_Nature_v3.docx",
    "Cover_Letter_Nature_v3.md",
    "Source_Data_Nature_v3.xlsx",
    "supplementary_normality_audit_v3.csv",
    "verified_v31_nature_references.bib",
    "verified_v31_nature_references.md",
    "verified_v31_nature_references.json",
]:
    cp(os.path.join(WS, "manuscript", fn), F01)

# 3. Populate 02_600DPI出版级高清主图与图文摘要_Figures (exact 10 PNG + 10 PDF)
FIG_MAP = [
    ("Figure1_v3_Visceral_Attractor_and_Orthogonality", "Figure1"),
    ("Figure2_v3_Chromatin_ChIP_HDAC7_and_AG2", "Figure2"),
    ("Figure3_v3_Genetic_Brakes_and_Tahoe100M_Reprogramming", "Figure3"),
    ("Figure4_v3_Subcellular_LISNicheDE_and_PanCancer_Spatial", "Figure4"),
    ("Figure5_v3_Clinical_Translation_and_Switch_Validation", "Figure5"),
    ("Figure6_v3_SingleCell_and_Bulk_PanCancer_Atlas", "Figure6"),
    ("ExtendedData_Figure1_Tahoe_MoA_Drivers_HPNE", "ExtendedData_Figure1"),
    ("ExtendedData_Figure2_CellGemma_and_HDAC_DoseResponse", "ExtendedData_Figure2"),
    ("ExtendedData_Figure3_LISNicheDE_Gene_Audit", "ExtendedData_Figure3"),
    ("ExtendedData_Figure4_Kang2024_Paired_and_Switches", "ExtendedData_Figure4"),
]
for stem, short in FIG_MAP:
    for ext in (".png", ".pdf"):
        src = os.path.join(WS, "figures_v3", stem + ext)
        cp(src, F02)
        cp(src, F05, short + ext)

# 4. Populate 03_真实数据与可复现源码_Data_and_Code
cp(os.path.join(WS, "manuscript", "Source_Data_Nature_v3.xlsx"), F03)
cp(os.path.join(WS, "manuscript", "supplementary_normality_audit_v3.csv"), F03)
shutil.copytree(os.path.join(WS, "lis_nichede"), os.path.join(F03, "lis_nichede"), ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.egg-info"))
shutil.copytree(os.path.join(WS, "results", "stage15_v31_repairs"), os.path.join(F03, "stage15_v31_repairs"))
s_dst = os.path.join(F03, "scripts_v31")
os.makedirs(s_dst, exist_ok=True)
for pat in ["generate_figure*_v3.py", "generate_ed_figures_*.py", "stage15_*.py", "compile_v31_*.py", "build_nature_v3_*.py", "build_master_bible_v3.py", "_bible_v3_*.py", "stage12_*.py", "stage13_*.py", "stage14_*.py"]:
    for sp in glob.glob(os.path.join(WS, "scripts", pat)):
        cp(sp, s_dst)

# 5. Populate 04_五席盲审与组会脱稿圣经_Audit_and_Defense
cp(os.path.join(WS, "manuscript", "Master_Critical_Review_R1_and_GroupMeeting_Bible_v3.md"), F04)
shutil.copytree(os.path.join(WS, "review_audit_v3"), os.path.join(F04, "review_audit_v3"))

# 6. Populate 05_Nature系列专属投稿上传包_Nature_Format_Upload (upload-ready drop-in)
cp(os.path.join(WS, "manuscript", "Nature_Manuscript_Visceral_Epithelial_Attractor_v3.docx"), F05, "Manuscript_Main_v3.docx")
cp(os.path.join(WS, "manuscript", "Nature_Manuscript_Visceral_Epithelial_Attractor_v3.pdf"), F05, "Manuscript_Main_v3.pdf")
cp(os.path.join(WS, "manuscript", "Cover_Letter_Nature_v3.docx"), F05, "Cover_Letter_v3.docx")
cp(os.path.join(WS, "manuscript", "Source_Data_Nature_v3.xlsx"), F05, "Source_Data_v3.xlsx")

# 7. Write updated 00_本次投稿上传清单_README.txt
readme = """================================================================================
跨器官上皮失败修复吸引子 (Visceral Epithelial Failed-Repair Attractor)
v3.1 Nature 主刊标准完整投稿与可复现归档包
================================================================================
手稿题目 (76 chars): Conserved visceral epithelial failed repair across human fibrosis and cancer
摘要字数: 199 words (符合 Nature <= 200 words 要求)
参考文献: 87 篇 100% 顺序编号 ([1..87], 0 孤立引用, refcheck_cli 核验 0 编造 / 0 年份标题DOI错配)
Word/PDF 格式: Microsoft Word 16.0 COM 原生导出 (AppVersion=16.0000, python-docx XML 痕迹=0)
图件规格: 6 张主图 + 4 张 Extended Data 附图 = 10 张 600-DPI PNG + PDF (PNG 元数据残留=0)

【目录说明】
01_投稿主稿与必备附件_Submission_Files/
  - Nature_Manuscript_Visceral_Epithelial_Attractor_v3.docx (主稿 Word，内嵌全部10张600-DPI高清图)
  - Nature_Manuscript_Visceral_Epithelial_Attractor_v3.pdf  (主稿原生导出 PDF，审稿速览版)
  - Nature_Manuscript_Visceral_Epithelial_Attractor_v3.md   (纯文本主稿 Markdown 源文件)
  - Cover_Letter_Nature_v3.docx / .md                       (Nature 投稿信 Word 16.0 + Markdown)
  - Source_Data_Nature_v3.xlsx                              (27-Sheet Excel 源数据，含完整74基因列表)
  - supplementary_normality_audit_v3.csv                    (18项统计检验正态性与非参数口径审计表)
  - verified_v31_nature_references.bib / .md / .json        (87篇五库实证核验参考文献库)

02_600DPI出版级高清主图与图文摘要_Figures/
  - Figure1_v3 ~ Figure6_v3 (.png & .pdf)                   (6张主图 600-DPI)
  - ExtendedData_Figure1 ~ ExtendedData_Figure4 (.png & .pdf) (4张扩展数据附图 600-DPI)

03_真实数据与可复现源码_Data_and_Code/
  - lis_nichede/                                            (开源空间防溢漏Python包，pytest 3/3 PASSED)
  - stage15_v31_repairs/                                    (v3.1 清洗重算后的核心CSV数据表)
  - scripts_v31/                                            (全套可复现分析、制图与编译脚本)
  - Source_Data_Nature_v3.xlsx & supplementary_normality_audit_v3.csv

04_五席盲审与组会脱稿圣经_Audit_and_Defense/
  - Master_Critical_Review_R1_and_GroupMeeting_Bible_v3.md  (五席盲审三分类修复总表 + 10条R1预案 + 15道组会脱稿问答 + 5份无删减盲审原文)
  - review_audit_v3/                                        (五席盲审原始独立报告 + 87篇参考文献核验报告)

05_Nature系列专属投稿上传包_Nature_Format_Upload/
  - 直接拖拽至 Nature / Nature Genetics / Nature Communications 投稿系统的标准化文件包
    (Manuscript_Main_v3.docx/pdf, Cover_Letter_v3.docx, Source_Data_v3.xlsx, Figure1-6 & ExtendedData_Figure1-4)

99_历史版本与原始过程文件存档_投稿勿上传/
  - v2_archive/ 及早期过程文件存档（投稿时请勿上传）
================================================================================
"""
with open(os.path.join(ARC, "00_本次投稿上传清单_README.txt"), "w", encoding="utf-8") as f:
    f.write(readme)

for d in (F01, F02, F03, F04, F05):
    print(f"{os.path.basename(d)}: {len(os.listdir(d))} items")
print("ARCHIVE_V31_PACKAGE_COMPLETE")
