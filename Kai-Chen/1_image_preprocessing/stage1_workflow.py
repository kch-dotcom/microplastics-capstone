"""Build/check the deduplicated stage-1 dataset and verified interpolation comparison."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys

sys.dont_write_bytecode = True
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps
from sklearn.metrics import f1_score

CLASSES = ('hard', 'line', 'pellet', 'foam')
METHODS = ('Nearest', 'Bilinear', 'Bicubic', 'Lanczos', 'Hamming', 'Cubic_B-spline', 'Mitchell-Netravali')
REFERENCE_OVERRIDE = None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pixel_hash(image):
    array = np.asarray(image.convert('RGB'))
    return hashlib.sha256(str(array.shape).encode() + array.tobytes()).hexdigest()


def dump(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')


def notebook_functions(root, method):
    """Use the same interpolation functions as the completed training runs."""
    path = next((root / '1.2_initial_screening' / method).glob('*.ipynb'))
    book = json.loads(path.read_text(encoding='utf-8'))
    source = '\n'.join(''.join(c['source']) for c in book['cells'] if c['cell_type'] == 'code')
    needed = {'preprocess_image', 'separable_resize', 'hamming_kernel', 'cubic_b_spline_kernel', 'mitchell_netravali_kernel'}
    nodes = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name in needed]
    namespace = {'np': np, 'Image': Image, 'ImageOps': ImageOps, 'IMAGE_SIZE': 224}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['preprocess_image']


def inventory(root):
    raw = root / '1.3_image_dataset/original_data/raw/DeepParticle/MICRO'
    reference = pd.read_csv(REFERENCE_OVERRIDE or root / '1.3_image_dataset/deduplication/source_reference.csv')
    assert len(reference) == 4795 and reference.path.is_unique
    assert not reference.groupby('source_group').split.nunique().gt(1).any()
    originals = {p.relative_to(raw).as_posix(): p for c in CLASSES for p in (raw / c).iterdir()
                 if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}}
    by_stem = {}
    for relative in originals:
        key = (Path(relative).parts[0], Path(relative).stem)
        assert key not in by_stem, f'Ambiguous original: {key}'
        by_stem[key] = relative
    rows = []
    for row in reference.to_dict('records'):
        relative = by_stem[(row['class'], Path(row['path']).stem)]
        with Image.open(raw / relative) as image:
            pixels = pixel_hash(image)
        rows.append({**row, 'raw_path': relative, 'file_sha256': sha(raw / relative), 'pixel_sha256': pixels})
    frame = pd.DataFrame(rows).sort_values(['split', 'class', 'raw_path']).reset_index(drop=True)
    assert set(frame.raw_path) == set(originals)
    for field in ('file_sha256', 'pixel_sha256'):
        assert not frame.groupby(field).split.nunique().gt(1).any(), f'Cross-split duplicate: {field}'
        assert not frame.groupby(field)['class'].nunique().gt(1).any(), f'Conflicting labels: {field}'
    keep = ~frame.file_sha256.duplicated()
    assert keep.equals(~frame.pixel_sha256.duplicated()), 'Pixel and file deduplication disagree'
    clean, duplicates = frame[keep].reset_index(drop=True), frame[~keep].reset_index(drop=True)
    assert len(clean) == 4100 and len(duplicates) == 695
    assert clean.split.value_counts().to_dict() == {'train': 2654, 'test': 772, 'validation': 674}
    duplicates['kept_raw_path'] = duplicates.file_sha256.map(clean.set_index('file_sha256').raw_path)
    return frame, clean, duplicates


def audit_comparison(root, clean):
    screen = root / '1.2_initial_screening'
    book = json.loads((screen / 'summary.ipynb').read_text(encoding='utf-8'))
    namespace = {'display': lambda *_: None}
    for cell_index in (1, 3):
        exec(compile(''.join(book['cells'][cell_index]['source']), str(screen / 'summary.ipynb'), 'exec'), namespace)
    records, initial, shared = [], {}, None
    for method in METHODS:
        for seed in (42, 43, 44):
            record = namespace['audit_method'](method, seed)
            folder = screen / method / 'runs' / record['run_id']
            manifest = pd.read_csv(folder / 'train_validation_manifest.csv')
            expected = clean[clean.split.isin(['train', 'validation'])][manifest.columns].reset_index(drop=True)
            assert expected.equals(manifest), f'Historical training input differs: {folder}'
            predictions = pd.read_csv(folder / 'best_validation_predictions.csv')
            assert f1_score(predictions.true_index, predictions.pred_index, labels=range(4), average='macro') == record['validation_macro_f1']
            assert initial.setdefault(seed, record['initial_state_sha256']) == record['initial_state_sha256']
            fields = {name: record[name] for name in ('comparison_config_sha256', 'class_weights', 'data_identity_sha256', 'environment')}
            if shared is None:
                shared = fields
            assert fields == shared, f'Comparison conditions differ: {folder}'
            timing = json.loads((folder / 'preprocessing_timing.json').read_text(encoding='utf-8'))
            records.append({'method': method, 'seed': seed, 'run_id': record['run_id'],
                'validation_macro_f1': record['validation_macro_f1'], 'best_epoch': record['best_epoch'],
                'preprocessing_ms_per_image': timing['median_ms_per_image'],
                'run_relative_path': folder.relative_to(root).as_posix(),
                'artifact_checksums_sha256': sha(folder / 'artifact_checksums.json')})
    table = pd.DataFrame(records)
    ranked = table.groupby('method').agg(validation_macro_f1_mean=('validation_macro_f1', 'mean'),
        validation_macro_f1_std=('validation_macro_f1', 'std'), preprocessing_ms_per_image=('preprocessing_ms_per_image', 'median')).reset_index()
    ranked = ranked.sort_values(['validation_macro_f1_mean', 'method'], ascending=[False, True]).reset_index(drop=True)
    ranked.insert(0, 'rank', np.arange(1, 8))
    gap = float(ranked.validation_macro_f1_mean.max() - ranked.loc[ranked.method == 'Bilinear', 'validation_macro_f1_mean'].iloc[0])
    assert gap <= .01
    return table, ranked, gap


def visual_comparison(root, destination, clean, functions):
    raw = root / '1.3_image_dataset/original_data/raw/DeepParticle/MICRO'
    output = destination / '1.1_interpolation_comparison/deduplicated_comparison'
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    samples = []
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 15)
    small = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 12)
    for label in CLASSES:
        candidates = clean[(clean.split == 'train') & (clean['class'] == label)].sort_values('raw_path')
        chosen = candidates.iloc[rng.choice(len(candidates), 10, replace=False)]
        canvas = Image.new('RGB', (8 * 180, 70 + 10 * 195), 'white')
        captions = []
        for row_number, row in enumerate(chosen.to_dict('records')):
            with Image.open(raw / row['raw_path']) as original:
                original = original.convert('RGB')
            values = [original]
            for method in METHODS:
                image = functions[method](original)
                target = output / 'processed_images' / method / label / Path(row['path']).name
                target.parent.mkdir(parents=True, exist_ok=True)
                image.save(target)
                values.append(image)
            for column, image in enumerate(values):
                thumb = ImageOps.contain(image, (160, 160), Image.Resampling.NEAREST)
                canvas.paste(thumb, (column * 180 + 10 + (160 - thumb.width)//2, 65 + row_number * 195 + (160-thumb.height)//2))
            captions.append(f"#{row_number+1} source {original.width} x {original.height}; full path in selected_samples.csv")
            samples.append({'class': label, 'row': row_number + 1, **row})
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 6), f'{label.title()} | ten distinct training originals | shared samples | model inputs: 224 x 224 RGB', font=font, fill='black')
        for column, method in enumerate(('Original display', *METHODS)):
            draw.text((column * 180 + 8, 35), method, font=small, fill='black')
        for row_number, caption in enumerate(captions):
            draw.text((8, 230 + row_number * 195), caption, font=small, fill='black')
        canvas.save(output / f'{label}.png')
    pd.DataFrame(samples).to_csv(output / 'selected_samples.csv', index=False)


def reports(destination, clean, ranked, records, gap):
    rows = '\n'.join(f'| {r.method} | {r.validation_macro_f1_mean:.4f} ± {r.validation_macro_f1_std:.4f} | {r.preprocessing_ms_per_image:.3f} |'
                     for r in ranked.itertuples(index=False))
    counts = pd.crosstab(clean.split, clean['class']).reindex(index=['train', 'validation', 'test'], columns=CLASSES)
    count_rows = '\n'.join('| ' + split + ' | ' + ' | '.join(map(str, row.tolist())) + f' | {int(row.sum())} |' for split, row in counts.iterrows())
    text = f'''# 原图去重与插值方法选择

当前第一阶段采用：**去重原图 → RGB → 边缘中位色填充为正方形 → Bilinear缩放至224×224。**

## 原图去重

原始4795个文件中，695组Hard图像各有两份完全相同的文件。按原始文件SHA-256去重，解码RGB像素哈希交叉核验，保留4100张不同内容的图像。每组按路径排序保留第一份。原始发布文件保留在raw目录，当前使用deduplicated目录。验证集和测试集未发现完全重复图像；原有来源分组划分保持不变。不同内容不代表颗粒或采集来源相互独立。

| 集合 | Hard | Line | Pellet | Foam | 总计 |
| --- | ---: | ---: | ---: | ---: | ---: |
{count_rows}

数据契约：[完整去重清单](1.3_image_dataset/deduplication/dataset_manifest.csv)、[重复项与保留项映射](1.3_image_dataset/deduplication/duplicates.csv)、[原始文件盘点](1.3_image_dataset/deduplication/original_inventory.csv)。

## 七种插值方法比较

复用并重新核验已有的7方法×3随机种子共21次完成实验。每次实验的训练2654张、验证674张清单，与当前原图去重清单逐行一致；原图哈希、保存文件校验和、初始权重配对、固定训练配置、最佳epoch和逐图验证预测均已核对。没有重新训练，也没有把旧的未去重训练结果标成新结果。

比较使用ResNet-18 ImageNet权重、种子42/43/44、batch32；冻结骨干5个epoch（lr0.001），全网微调10个epoch（lr0.0001），加权损失使用去重后的训练计数；仅训练图像随机水平/垂直翻转。冻结阶段骨干统计量固定，原图验证Macro-F1选权重。Hamming、Cubic B-spline和Mitchell-Netravali使用初筛notebook记录的自定义核实现，图像预览也使用这些相同实现。

| 方法 | 验证Macro-F1均值 ± 样本标准差 | 历史预处理耗时 ms/图 |
| --- | ---: | ---: |
{rows}

耗时为各种子记录的预处理测量中位数；每次测量使用相同256张图、预热5次、重复3轮，包含打开/解码、RGB、填充和缩放。操作系统缓存未控制，小幅耗时差不代表统计显著性。

## 确认使用Bilinear

Lanczos的验证均值最高。Bilinear落后{gap:.6f}（约{gap*100:.3f}个百分点），位于项目原有0.01 Macro-F1实用容差内。Bilinear的样本标准差在本次七方法比较中最小，记录耗时也低于另两个入围方法Lanczos和Bicubic。结合用户明确指定的后续统一输入，选择Bilinear作为工程方案。该决定不声称Bilinear分数第一，也不证明方法统计等效；Lanczos和Bicubic保留为对照。

第一阶段比较没有读取模型测试指标。测试集只为全数据去重和文件完整性而盘点，不用于选择插值方案。已有测试集曾在后续历史实验中使用，本次不会使其重新成为未接触的最终独立测试集。

[21次实验明细](1.2_initial_screening/verified_comparison/experiment_log.csv) · [完整比较表](1.2_initial_screening/verified_comparison/comparison.csv) · [选择记录](selection.json) · [比较图](1.2_initial_screening/verified_comparison/comparison.png)

## 当前数据入口

后续阶段应使用 `1.3_image_dataset/Bilinear_deduplicated/` 和 `1.3_image_dataset/deduplication/dataset_manifest.csv`。当前有4100张RGB、224×224图像，文件名与清单path列对应。不要重新从历史Bilinear目录推断数据划分。

`original_data/raw/`、原来的 `Bilinear/`、原来的插值预览和各历史runs保留作追溯；它们不代表本次去重数据入口。本次只修改第一阶段；第二至第五阶段既有实验仍使用历史数据口径，后续需要分别迁移或重跑，不能直接改名为去重实验。

## 图片预览

以下每类10张图均从去重后的训练集抽取，相同原图用于全部七种方法；完整路径在[样本清单](1.1_interpolation_comparison/deduplicated_comparison/selected_samples.csv)。显示缩略图不改变保存的模型输入。

![Hard](1.1_interpolation_comparison/deduplicated_comparison/hard.png)

![Line](1.1_interpolation_comparison/deduplicated_comparison/line.png)

![Pellet](1.1_interpolation_comparison/deduplicated_comparison/pellet.png)

![Foam](1.1_interpolation_comparison/deduplicated_comparison/foam.png)
'''
    (destination / 'REPORT_ZH.md').write_text(text, encoding='utf-8')
    (destination / 'README.md').write_text('''# 第一阶段 原图去重与Bilinear输入

当前数据已按原始文件内容去重：4795个文件 → 4100张不同内容图像；训练2654、验证674、测试772。

已核验去重后的七种插值方法、三个随机种子结果，选用Bilinear作为后续统一输入。

- [详细报告与比较图](REPORT_ZH.md)
- [机器可读的选择与数据入口](selection.json)
- [去重数据清单](1.3_image_dataset/deduplication/dataset_manifest.csv)
- [重复项映射](1.3_image_dataset/deduplication/duplicates.csv)
- 当前原图目录：`1.3_image_dataset/original_data/deduplicated/`
- 当前Bilinear输入：`1.3_image_dataset/Bilinear_deduplicated/`

原始raw、旧Bilinear和历史runs保留用于追溯；当前入口以上述清单为准。后续阶段尚未迁移至去重数据。

只读核验：`python stage1_workflow.py --check`

从原图重建本阶段派生数据及报告：`python stage1_workflow.py --build`

初筛notebook已改为读取本阶段去重清单与去重原图。运行初筛会新建训练run；本次复用了输入完全相同、核验通过的21个历史去重run。
''', encoding='utf-8')


def build(root, destination):
    frame, clean, duplicates = inventory(root)
    records, ranked, gap = audit_comparison(root, clean)
    functions = {method: notebook_functions(root, method) for method in METHODS}
    data = destination / '1.3_image_dataset'
    metadata = data / 'deduplication'
    metadata.mkdir(parents=True, exist_ok=True)
    for name, table in [('original_inventory.csv', frame), ('dataset_manifest.csv', clean), ('duplicates.csv', duplicates)]:
        table.to_csv(metadata / name, index=False)
    if root != destination:
        shutil.copy2(REFERENCE_OVERRIDE or root / '1.3_image_dataset/deduplication/source_reference.csv', metadata / 'source_reference.csv')
    raw = root / '1.3_image_dataset/original_data/raw/DeepParticle/MICRO'
    for index, row in enumerate(clean.itertuples(index=False), 1):
        target = data / 'original_data/deduplicated' / row.raw_path
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            assert sha(target) == row.file_sha256, f'Refusing to replace a changed original: {target}'
        else:
            shutil.copy2(raw / row.raw_path, target)
        with Image.open(raw / row.raw_path) as image:
            processed = functions['Bilinear'](image)
        target = data / 'Bilinear_deduplicated' / row.path
        target.parent.mkdir(parents=True, exist_ok=True)
        processed.save(target)
        if index % 1000 == 0:
            print(f'Prepared {index}/4100 deduplicated original/Bilinear pairs', flush=True)
    output = destination / '1.2_initial_screening/verified_comparison'
    output.mkdir(parents=True, exist_ok=True)
    records.to_csv(output / 'experiment_log.csv', index=False)
    ranked.to_csv(output / 'comparison.csv', index=False)
    fig, axis = plt.subplots(figsize=(10, 5))
    colors = ['#147d64' if x == 'Bilinear' else '#748da6' for x in ranked.method]
    axis.barh(ranked.method, ranked.validation_macro_f1_mean, xerr=ranked.validation_macro_f1_std, color=colors, capsize=4)
    axis.invert_yaxis()
    axis.set_xlim(0, 1)
    axis.set_xlabel('Validation macro-F1: mean +/- sample SD across three seeds')
    axis.set_title('Same deduplicated training originals: seven interpolation methods')
    for i, row in enumerate(ranked.itertuples(index=False)):
        axis.text(.02, i, f'{row.validation_macro_f1_mean:.4f} +/- {row.validation_macro_f1_std:.4f}', va='center', color='white')
    fig.tight_layout()
    fig.savefig(output / 'comparison.png', dpi=160)
    plt.close(fig)
    visual_comparison(root, destination, clean, functions)
    dump(destination / 'selection.json', {'selected_method': 'Bilinear', 'decision': 'practical project choice within existing 0.01 validation tolerance',
        'highest_validation_mean_method': ranked.iloc[0].method, 'gap_to_highest_validation_mean': gap,
        'equivalence_claim': False, 'training_runs_reused_and_verified': 21, 'new_training_runs': 0,
        'test_metrics_used_for_selection': False, 'raw_directory': '1.3_image_dataset/original_data/deduplicated',
        'image_directory': '1.3_image_dataset/Bilinear_deduplicated',
        'manifest': '1.3_image_dataset/deduplication/dataset_manifest.csv', 'split_counts': clean.split.value_counts().to_dict(),
        'input': {'color_mode': 'RGB', 'square_padding': 'median border color', 'size': [224, 224], 'interpolation': 'Pillow Bilinear'},
        'original_file_count': 4795, 'deduplicated_count': 4100, 'excluded_duplicate_copies': 695,
        'historical_data_preserved': True, 'later_stages_migrated': False})
    reports(destination, clean, ranked, records, gap)
    print('BUILD COMPLETE', destination, flush=True)


def check(root, source_root=None):
    source_root = source_root or root
    frame, clean, duplicates = inventory(source_root)
    metadata = root / '1.3_image_dataset/deduplication'
    stored = pd.read_csv(metadata / 'dataset_manifest.csv')
    assert stored.equals(clean)
    assert pd.read_csv(metadata / 'duplicates.csv').equals(duplicates)
    records, ranked, gap = audit_comparison(source_root, clean)
    table = pd.read_csv(root / '1.2_initial_screening/verified_comparison/comparison.csv')
    assert table.method.tolist() == ranked.method.tolist()
    assert np.allclose(table.select_dtypes('number'), ranked.select_dtypes('number'), atol=1e-14, rtol=0)
    raw_dir = root / '1.3_image_dataset/original_data/deduplicated'
    image_dir = root / '1.3_image_dataset/Bilinear_deduplicated'
    assert {p.relative_to(raw_dir).as_posix() for p in raw_dir.rglob('*') if p.is_file()} == set(clean.raw_path)
    assert {p.relative_to(image_dir).as_posix() for p in image_dir.rglob('*') if p.is_file()} == set(clean.path)
    process = notebook_functions(source_root, 'Bilinear')
    processed_hashes = []
    for row in clean.itertuples(index=False):
        assert sha(raw_dir / row.raw_path) == row.file_sha256
        with Image.open(image_dir / row.path) as output, Image.open(raw_dir / row.raw_path) as original:
            assert output.mode == 'RGB' and output.size == (224, 224)
            assert np.array_equal(np.asarray(output), np.asarray(process(original))), row.path
            processed_hashes.append(pixel_hash(output))
    assert len(set(processed_hashes)) == 4100
    import re
    links = 0
    for filename in ('README.md', 'REPORT_ZH.md'):
        for link in re.findall(r'\]\(([^)]+)\)', (root / filename).read_text(encoding='utf-8')):
            assert (root / link).exists(), (filename, link)
            links += 1
    result = {'passed': True, 'checked_at_utc': datetime.now(timezone.utc).isoformat(),
        'original_files_hashed': 4795, 'deduplicated_originals': 4100, 'removed_duplicate_copies': 695,
        'file_and_decoded_rgb_deduplication_agree': True, 'no_exact_cross_split_duplicates': True,
        'source_groups_disjoint': True, 'bilinear_images_pixel_verified': 4100,
        'historical_deduplicated_training_runs_verified': len(records), 'new_training_runs': 0,
        'report_links_checked': links, 'bilinear_gap_to_best_mean': gap}
    return result


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--reference', type=Path, help='Reference manifest override for preparing a staged publication')
    parser.add_argument('--build', action='store_true')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    REFERENCE_OVERRIDE = args.reference
    source, output = args.root.resolve(), (args.output_root or args.root).resolve()
    if args.build:
        build(source, output)
        receipt = check(output, source)
        dump(output / 'acceptance.json', receipt)
    else:
        receipt = check(output, source)
    print(json.dumps(receipt, ensure_ascii=False, indent=2), flush=True)
