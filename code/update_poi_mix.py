# -*- coding: utf-8 -*-
"""
外科式更新 poi_mix：清洗 POI bigType 噪声 + 归并到 6 个功能类 + Shannon 熵
- 只改 poi_mix 列，其他指标完全不动
- 对 grid 和 community 两套空间单元分别处理
- 更新 shp / gpkg / csv 几套输出
- lu_mix 字段不改名（保持下游分析脚本兼容），仅在方法学表达上改称 land-cover heterogeneity

注意字段名差异:
  grid_result.shp/.gpkg:  poi_mix
  grid_result.csv:        X_Diversity_POI_mix_Shannon_POI功能混合度
  community.shp/.gpkg:    POI功能   (shp 10-byte 截断的中文名)
  community.csv:          poi_mix
  community2.csv:         X_Diversity_POI_mix_Shannon_POI功能混合度
"""
import sys, io, re
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd

TARGET_CRS = 'EPSG:32651'
SRC_GDB = r'D:\城市活力gis 相关\之前的数据，可能用不到了\源数据.gdb\源数据.gdb'
BASE = Path(r'D:\城市活力gis 相关\4.6最新数据 -claude')
SHP_DIR = BASE / '各种shp'

GRID_SHP = SHP_DIR / 'grid_result.shp'
GRID_GPKG = SHP_DIR / 'grid_result.gpkg'
GRID_CSV = BASE / 'grid_result.csv'
GRID_CSV_COL = 'X_Diversity_POI_mix_Shannon_POI功能混合度'

COMM_SHP = SHP_DIR / 'community.shp'
COMM_GPKG = SHP_DIR / 'community.gpkg'
COMM_CSV = BASE / 'community.csv'
COMM_CSV2 = BASE / 'community2.csv'
COMM_SHP_COL = 'POI功能'
COMM_CSV2_COL = 'X_Diversity_POI_mix_Shannon_POI功能混合度'

# ============================================================
# 6 类功能归并表 + 噪声类剔除表
# ============================================================
NOISE_BIGTYPES_STRIPPED = {
    '[]', '',
    '地名地址信息',
    '道路附属设施',
    '公共设施', '室内设施',
}

def is_floor_code(s):
    """判断 bigType 是否是楼层代码污染 (F1, B1, 1F, L1, LG2, GF, P1, RG, BM, 4.5F, M1 等)"""
    if not isinstance(s, str):
        return False
    s = s.strip()
    if len(s) > 4:
        return False
    if any('一' <= c <= '鿿' for c in s):
        return False
    if re.fullmatch(r'[A-Z0-9.]{1,4}[A-Z]?', s):
        return True
    return False

BIGTYPE_TO_FUNC6 = {
    '购物服务': '商业零售',
    '生活服务': '商业零售',
    '金融保险服务': '商业零售',
    '住宿服务': '商业零售',
    '汽车服务': '商业零售',
    '汽车销售': '商业零售',
    '汽车维修': '商业零售',
    '摩托车服务': '商业零售',
    '餐饮服务': '餐饮',
    '公司企业': '商务办公',
    '商务住宅': '商务办公',
    '政府机构及社会团体': '公共服务',
    '医疗保健服务': '公共服务',
    '科教文化服务': '公共服务',
    '体育休闲服务': '休闲娱乐',
    '风景名胜': '休闲娱乐',
    '交通设施服务': '交通设施',
}
FUNC6_CATS = ['商业零售', '餐饮', '商务办公', '公共服务', '休闲娱乐', '交通设施']

def log(msg):
    print(msg, flush=True)

# ============================================================
# 1. 加载 POI + 清洗 + 归类
# ============================================================
log('[1/6] 加载 POI...')
poi = gpd.read_file(SRC_GDB, layer='POI', columns=['bigType', 'geometry'])
log(f'  POI 原始数: {len(poi):,}  CRS: {poi.crs}')

if poi.crs.to_string().upper() != TARGET_CRS:
    log('  重投影到 EPSG:32651...')
    poi = poi.to_crs(TARGET_CRS)

# bigType 去除首尾空白（源数据有带空格的 '[]'）
poi['bt'] = poi['bigType'].astype(str).str.strip()

# 清洗1: 剔除 '[]' 空值 / NaN / 空串
before = len(poi)
mask_empty = poi['bt'].isin(['[]', '', 'nan', 'None'])
n_empty = mask_empty.sum()
poi = poi[~mask_empty].copy()
log(f'  剔除空值 ([]/NaN/空串): -{n_empty:,}')

# 清洗2: 剔除楼层代码污染
mask_floor = poi['bt'].apply(is_floor_code)
n_floor = mask_floor.sum()
poi = poi[~mask_floor].copy()
log(f'  剔除楼层代码污染: -{n_floor:,}')

# 清洗3: 剔除其他噪声类
mask_noise = poi['bt'].isin(NOISE_BIGTYPES_STRIPPED)
n_noise = mask_noise.sum()
poi = poi[~mask_noise].copy()
log(f'  剔除其他噪声类 (地名地址/道路附属等): -{n_noise:,}')

# 归并到 6 类
poi['func6'] = poi['bt'].map(BIGTYPE_TO_FUNC6)
mask_unmapped = poi['func6'].isna()
n_unmapped = mask_unmapped.sum()
if n_unmapped > 0:
    unmapped_types = poi.loc[mask_unmapped, 'bt'].value_counts()
    log(f'  警告: {n_unmapped} 条未映射 bigType 将被剔除:')
    for t, c in unmapped_types.head(10).items():
        log(f'    - {t!r}: {c}')
    poi = poi[~mask_unmapped].copy()

log(f'  清洗后有效 POI: {len(poi):,} (保留率 {len(poi)/before*100:.1f}%)')
log(f'  6类分布:')
func_counts = poi['func6'].value_counts().reindex(FUNC6_CATS, fill_value=0)
for cat, cnt in func_counts.items():
    log(f'    {cat}: {cnt:,} ({cnt/len(poi)*100:.1f}%)')

# ============================================================
# 2. Shannon 熵 + 空间单元匹配
# ============================================================
def shannon6(series):
    counts = series.value_counts()
    total = counts.sum()
    if total == 0:
        return 0.0
    probs = counts / total
    return float(-np.sum(probs * np.log(probs)))

def compute_poi_mix_for_zones(zones_gdf, name):
    log(f'\n[sjoin] {name}...')
    z = zones_gdf[['geometry']].copy().reset_index(drop=True)
    z['_zuid'] = np.arange(len(z))
    if poi.crs != z.crs:
        p = poi[['func6', 'geometry']].to_crs(z.crs)
    else:
        p = poi[['func6', 'geometry']]
    joined = gpd.sjoin(p, z[['_zuid', 'geometry']], how='inner', predicate='within')
    log(f'  落入 {name} 的有效POI: {len(joined):,}')
    log(f'  覆盖 {name} 的单元数: {joined["_zuid"].nunique():,} / {len(z)}')
    ent = joined.groupby('_zuid')['func6'].apply(shannon6)
    result = np.zeros(len(z), dtype=float)
    for zuid, e in ent.items():
        result[zuid] = e
    return result  # 按照 zones_gdf 原始顺序的一维数组

def stats(arr, label):
    a = pd.Series(arr).astype(float)
    return f'{label}: mean={a.mean():.4f}, std={a.std():.4f}, max={a.max():.4f}, n0={(a==0).sum()}'

# ============================================================
# 3. 处理 grid
# ============================================================
log('\n========== GRID ==========')
log('[2/6] 加载 grid_result.shp...')
grid = gpd.read_file(GRID_SHP)
log(f'  grid: {len(grid)} 行, CRS={grid.crs}')
if grid.crs.to_string().upper() != TARGET_CRS:
    grid = grid.to_crs(TARGET_CRS)

old_grid_mix = grid['poi_mix'].values.copy() if 'poi_mix' in grid.columns else None
new_grid_mix = compute_poi_mix_for_zones(grid, 'grid')
grid['poi_mix'] = new_grid_mix

if old_grid_mix is not None:
    log('  ' + stats(old_grid_mix, 'grid 旧 poi_mix'))
log('  ' + stats(new_grid_mix, 'grid 新 poi_mix'))
if old_grid_mix is not None:
    corr = pd.Series(old_grid_mix).corr(pd.Series(new_grid_mix))
    log(f'  grid 新旧 Pearson 相关: {corr:.4f}')

# ============================================================
# 4. 处理 community
# ============================================================
log('\n========== COMMUNITY ==========')
log('[3/6] 加载 community.shp...')
comm = gpd.read_file(COMM_SHP)
log(f'  community: {len(comm)} 行, CRS={comm.crs}')
if comm.crs.to_string().upper() != TARGET_CRS:
    comm = comm.to_crs(TARGET_CRS)

old_col = COMM_SHP_COL if COMM_SHP_COL in comm.columns else ('poi_mix' if 'poi_mix' in comm.columns else None)
old_comm_mix = comm[old_col].values.copy() if old_col else None
log(f'  community.shp 旧 poi_mix 列名: {old_col!r}')

new_comm_mix = compute_poi_mix_for_zones(comm, 'community')
# 写回同一列名（保持下游兼容）
target_col = old_col if old_col else 'poi_mix'
comm[target_col] = new_comm_mix

if old_comm_mix is not None:
    log('  ' + stats(old_comm_mix, 'comm 旧 poi_mix'))
log('  ' + stats(new_comm_mix, 'comm 新 poi_mix'))
if old_comm_mix is not None:
    corr_c = pd.Series(old_comm_mix).corr(pd.Series(new_comm_mix))
    log(f'  comm 新旧 Pearson 相关: {corr_c:.4f}')

# ============================================================
# 5. 写回 shp / gpkg
# ============================================================
log('\n[4/6] 写回 grid shp + gpkg...')
grid.to_file(GRID_SHP, encoding='utf-8')
grid.to_file(GRID_GPKG, driver='GPKG')
log('  OK')

log('[5/6] 写回 community shp + gpkg...')
comm.to_file(COMM_SHP, encoding='utf-8')
comm.to_file(COMM_GPKG, driver='GPKG')
log('  OK')

# ============================================================
# 6. 同步更新 csv
# ============================================================
log('\n[6/6] 同步更新 csv...')

def update_csv(csv_path, target_col, new_values, label):
    if not csv_path.exists():
        log(f'  [SKIP] {label} csv 不存在: {csv_path}')
        return
    df = pd.read_csv(csv_path)
    if len(df) != len(new_values):
        log(f'  [SKIP] {label} csv 行数 {len(df)} 与 new_values 长度 {len(new_values)} 不一致')
        return
    if target_col not in df.columns:
        log(f'  [警告] {label} csv 无列 {target_col!r}，可用列含 poi_mix? '
            f'poi_mix={"poi_mix" in df.columns}')
        # 尝试回退
        candidates = [c for c in df.columns if 'poi_mix' in c.lower() or 'POI功能' in c]
        if not candidates:
            log(f'  [SKIP] 找不到任何 poi_mix 列')
            return
        target_col = candidates[0]
        log(f'  [回退] 使用 {target_col!r}')
    df[target_col] = new_values
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    log(f'  已更新 {csv_path} (列 {target_col!r})')

update_csv(GRID_CSV, GRID_CSV_COL, new_grid_mix, 'grid_result.csv')
update_csv(COMM_CSV, 'poi_mix', new_comm_mix, 'community.csv')
update_csv(COMM_CSV2, COMM_CSV2_COL, new_comm_mix, 'community2.csv')

log('\n完成。')
