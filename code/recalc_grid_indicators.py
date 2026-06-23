# -*- coding: utf-8 -*-
"""
重算网格指标脚本 v4 (2026-04-22 更新 poi_mix 清洗+6功能类)
将源数据.gdb中的原始数据直接与正确的32651网格做空间分析，
计算11个5D指标 + 4个空间句法指标 + 6个街景感知指标

修复历史:
- v3 (2026-04-08):
  - 建筑密度: overlay裁剪后计算面积（不用质心法）
  - 土地利用混合度: overlay裁剪后用裁剪面积算Shannon熵
  - 到城市中心距离: 多中心取最近，单位米
  - 服务设施可达性: 500m缓冲区POI计数 + min-max归一化列
  - 街景depressing: 过滤原始数据异常值(>1的clip到1)
  - Shapefile字段名: 英文短名避免截断
- v4 (2026-04-22):
  - poi_mix: 原始 bigType 有 40% 空值 + 楼层代码污染 + 地名地址等非功能类,
    先剔除噪声再归并到 6 个功能大类(商业零售/餐饮/商务办公/公共服务/休闲娱乐/交通设施),
    再算 Shannon 熵, 与活力代理 Spearman 明显提升 (grid wb_density +0.43 → +0.49)
  - lu_mix: 字段名和值保持不变以兼容 250+ 下游分析文件, 但在 CLAUDE.md 和论文里
    须称为 "land-cover heterogeneity (LC het)" — 因为源数据是 land-cover 8 类非 land-use
  - SRC_GDB 路径修正: 源数据.gdb 已迁移到 "之前的数据，可能用不到了" 目录下
"""
import warnings
warnings.filterwarnings('ignore')
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import geopandas as gpd
import numpy as np
from shapely.strtree import STRtree
import time

# ============================================================
# 路径配置
# ============================================================
GRID_PATH = r'D:\城市活力gis 相关\4.6最新数据 -claude\new——gride.shp'
SRC_GDB = r'D:\城市活力gis 相关\之前的数据，可能用不到了\源数据.gdb\源数据.gdb'
STREETVIEW_GDB = r'D:\城市活力gis 相关\4.6源数据\新建文件夹 (2)\过程数据.gdb'
OUTPUT_PATH = r'D:\城市活力gis 相关\4.6最新数据 -claude\grid_result.shp'
OUTPUT_GPKG = r'D:\城市活力gis 相关\4.6最新数据 -claude\grid_result.gpkg'
TARGET_CRS = 'EPSG:32651'

# ============================================================
# POI 清洗 + 功能归并 (v4 修订 2026-04-22)
# 原始 bigType 含 40% 空值 / 楼层代码污染 / 非功能类，
# 剔除噪声后归并到 6 个功能大类再算 Shannon 熵
# ============================================================
import re

POI_NOISE_STRIPPED = {
    '[]', '', 'nan', 'None',
    '地名地址信息',                        # 街道/地标抽象点
    '道路附属设施',
    '公共设施', '室内设施',                # 数量极少 + 语义模糊
}

def _is_floor_code(s):
    """识别楼层代码污染: F1 / B1F / 4.5F / LG2 / GF / RG / M1 等"""
    if not isinstance(s, str):
        return False
    s = s.strip()
    if len(s) > 4 or any('一' <= c <= '鿿' for c in s):
        return False
    return bool(re.fullmatch(r'[A-Z0-9.]{1,4}[A-Z]?', s))

BIGTYPE_TO_FUNC6 = {
    '购物服务': '商业零售', '生活服务': '商业零售', '金融保险服务': '商业零售',
    '住宿服务': '商业零售', '汽车服务': '商业零售', '汽车销售': '商业零售',
    '汽车维修': '商业零售', '摩托车服务': '商业零售',
    '餐饮服务': '餐饮',
    '公司企业': '商务办公', '商务住宅': '商务办公',
    '政府机构及社会团体': '公共服务', '医疗保健服务': '公共服务', '科教文化服务': '公共服务',
    '体育休闲服务': '休闲娱乐', '风景名胜': '休闲娱乐',
    '交通设施服务': '交通设施',
}
FUNC6_CATS = ['商业零售', '餐饮', '商务办公', '公共服务', '休闲娱乐', '交通设施']

def clean_and_classify_poi(poi_gdf):
    """剔除噪声 + 归并到 6 类，返回新增 func6 列的 GeoDataFrame"""
    poi_gdf = poi_gdf.copy()
    poi_gdf['_bt'] = poi_gdf['bigType'].astype(str).str.strip()
    poi_gdf = poi_gdf[~poi_gdf['_bt'].isin(POI_NOISE_STRIPPED)]
    poi_gdf = poi_gdf[~poi_gdf['_bt'].apply(_is_floor_code)]
    poi_gdf['func6'] = poi_gdf['_bt'].map(BIGTYPE_TO_FUNC6)
    poi_gdf = poi_gdf[poi_gdf['func6'].notna()].copy()
    return poi_gdf.drop(columns=['_bt'])

def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)

# ============================================================
# 辅助函数
# ============================================================
def count_points_in_grids(points_gdf, grids_gdf):
    joined = gpd.sjoin(points_gdf[['geometry']], grids_gdf[['geometry']], how='inner', predicate='within')
    return joined.groupby('index_right').size()

def shannon_entropy(group):
    counts = group.value_counts()
    total = counts.sum()
    if total == 0:
        return 0
    probs = counts / total
    return -np.sum(probs * np.log(probs))

def min_max_norm(series):
    smin, smax = series.min(), series.max()
    if smax == smin:
        return series * 0
    return (series - smin) / (smax - smin)

# ============================================================
# 1. 加载网格
# ============================================================
log('加载新网格...')
grids = gpd.read_file(GRID_PATH)
grids = grids[['geometry']].copy()
grids['grid_id'] = range(len(grids))
grids['area_km2'] = grids.geometry.area / 1e6
grids['centroid'] = grids.geometry.centroid
log(f'网格数: {len(grids)}, CRS: {grids.crs}')

# ============================================================
# 2. Density 指标
# ============================================================

# --- 2.1 POI密度 ---
log('[1/21] POI密度...')
poi = gpd.read_file(SRC_GDB, layer='POI', columns=['bigType', 'geometry'])
if poi.crs != grids.crs:
    poi = poi.to_crs(TARGET_CRS)

poi_counts = count_points_in_grids(poi, grids)
grids['poi_den'] = poi_counts.reindex(grids.index, fill_value=0) / grids['area_km2']
log(f'  mean={grids["poi_den"].mean():.1f}')

# --- 2.2 建筑密度 (overlay裁剪) ---
log('[2/21] 建筑密度...')
buildings = gpd.read_file(SRC_GDB, layer='建筑', columns=['geometry'])
if buildings.crs != grids.crs:
    buildings = buildings.to_crs(TARGET_CRS)

grids['_uid'] = grids.index
bld_clipped = gpd.overlay(buildings[['geometry']], grids[['_uid', 'geometry']], how='intersection')
bld_clipped['clip_area'] = bld_clipped.geometry.area
bld_area_sum = bld_clipped.groupby('_uid')['clip_area'].sum()
grids['bld_den'] = bld_area_sum.reindex(grids.index, fill_value=0) / grids.geometry.area
grids = grids.drop(columns=['_uid'])
log(f'  mean={grids["bld_den"].mean():.4f}, max={grids["bld_den"].max():.4f}')

del buildings, bld_clipped

# --- 2.3 路网密度 ---
log('[3/21] 路网密度...')
roads = gpd.read_file(SRC_GDB, layer='road', columns=['geometry'])
if roads.crs != grids.crs:
    roads = roads.to_crs(TARGET_CRS)

grids['_uid'] = grids.index
roads_clipped = gpd.overlay(roads[['geometry']], grids[['_uid', 'geometry']], how='intersection')
roads_clipped['clip_len'] = roads_clipped.geometry.length
road_len_sum = roads_clipped.groupby('_uid')['clip_len'].sum()
grids['road_den'] = (road_len_sum.reindex(grids.index, fill_value=0) / 1000) / grids['area_km2']
grids = grids.drop(columns=['_uid'])
log(f'  mean={grids["road_den"].mean():.2f} km/km2')

del roads, roads_clipped

# ============================================================
# 3. Diversity 指标
# ============================================================

# --- 3.1 POI功能混合度 (v4: 清洗 + 归并到6功能类后再算 Shannon 熵) ---
log('[4/21] POI功能混合度 (清洗+6功能类)...')
poi_clean = clean_and_classify_poi(poi)
log(f'  POI清洗后: {len(poi_clean):,} (保留率 {len(poi_clean)/len(poi)*100:.1f}%)')
poi_joined = gpd.sjoin(poi_clean[['func6', 'geometry']], grids[['geometry']],
                       how='inner', predicate='within')
poi_entropy = poi_joined.groupby('index_right')['func6'].apply(shannon_entropy)
grids['poi_mix'] = poi_entropy.reindex(grids.index, fill_value=0)
log(f'  mean={grids["poi_mix"].mean():.3f}, max={grids["poi_mix"].max():.3f} (理论上限 ln(6)≈1.792)')

del poi, poi_clean, poi_joined

# --- 3.2 土地覆盖异质性 lu_mix (overlay裁剪 + 裁剪面积)
#      注: 8 类数据(不透水面/建筑/草地/林地/耕地/灌木/草本湿地/荒漠) 是"土地覆盖"非"土地利用"
#      本字段实质是 land-cover heterogeneity, 在城乡过渡带取高值, 作为控制变量使用
#      字段名保留 lu_mix 以兼容 250+ 下游文件; 论文/说明里应称为 "land-cover heterogeneity (LC het)" ---
log('[5/21] 土地利用混合度...')
landuse = gpd.read_file(SRC_GDB, layer='用地数据', columns=['类别', 'geometry'])
if landuse.crs != grids.crs:
    landuse = landuse.to_crs(TARGET_CRS)

log('  overlay裁剪用地到网格（数据量大，需要较长时间）...')
grids['_uid'] = grids.index
lu_clipped = gpd.overlay(landuse[['类别', 'geometry']], grids[['_uid', 'geometry']], how='intersection')
lu_clipped['clip_area'] = lu_clipped.geometry.area

def landuse_entropy(group):
    area_by_type = group.groupby('类别')['clip_area'].sum()
    total = area_by_type.sum()
    if total == 0:
        return 0
    probs = area_by_type / total
    return -np.sum(probs * np.log(probs))

lu_entropy = lu_clipped.groupby('_uid').apply(landuse_entropy)
grids['lu_mix'] = lu_entropy.reindex(grids.index, fill_value=0)
grids = grids.drop(columns=['_uid'])
log(f'  mean={grids["lu_mix"].mean():.3f}')

del landuse, lu_clipped

# ============================================================
# 4. Design 指标
# ============================================================

# --- 4.1 交叉口密度 ---
log('[6/21] 交叉口密度...')
intersections = gpd.read_file(SRC_GDB, layer='交叉口', columns=['geometry'])
if intersections.crs != grids.crs:
    intersections = intersections.to_crs(TARGET_CRS)

int_counts = count_points_in_grids(intersections, grids)
grids['int_den'] = int_counts.reindex(grids.index, fill_value=0) / grids['area_km2']
log(f'  mean={grids["int_den"].mean():.1f}')

# --- 4.2 路网连通性 ---
log('[7/21] 路网连通性...')
dangling = gpd.read_file(SRC_GDB, layer='悬挂折点', columns=['geometry'])
if dangling.crs != grids.crs:
    dangling = dangling.to_crs(TARGET_CRS)

dang_counts = count_points_in_grids(dangling, grids)
int_series = int_counts.reindex(grids.index, fill_value=0)
dang_series = dang_counts.reindex(grids.index, fill_value=0)
grids['road_conn'] = np.where(
    (int_series + dang_series) > 0,
    int_series / (int_series + dang_series),
    0
)
log(f'  mean={grids["road_conn"].mean():.3f}')

del intersections, dangling

# ============================================================
# 5. Distance to Transit 指标
# ============================================================

# --- 5.1 公交站点密度 ---
log('[8/21] 公交站点密度...')
bus_stops = gpd.read_file(SRC_GDB, layer='公交车站', columns=['geometry'])
if bus_stops.crs != grids.crs:
    bus_stops = bus_stops.to_crs(TARGET_CRS)

bus_counts = count_points_in_grids(bus_stops, grids)
grids['bus_den'] = bus_counts.reindex(grids.index, fill_value=0) / grids['area_km2']
log(f'  mean={grids["bus_den"].mean():.1f}')

del bus_stops

# --- 5.2 到最近地铁站距离 (米) ---
log('[9/21] 到最近地铁站距离...')
metro = gpd.read_file(SRC_GDB, layer='地铁车站', columns=['geometry'])
if metro.crs != grids.crs:
    metro = metro.to_crs(TARGET_CRS)

metro_coords = metro.geometry.apply(lambda g: (round(g.x, 0), round(g.y, 0)))
metro_unique = metro.loc[~metro_coords.duplicated()].copy()
log(f'  去重后地铁站: {len(metro_unique)}')

centroids = grids['centroid']
metro_points = metro_unique.geometry.values
metro_tree = STRtree(metro_points)

nearest_metro_dist = []
for c in centroids:
    nearest_idx = metro_tree.nearest(c)
    dist = c.distance(metro_points[nearest_idx])
    nearest_metro_dist.append(dist)

grids['d_metro'] = nearest_metro_dist  # 单位：米
log(f'  mean={grids["d_metro"].mean():.0f} m')

del metro, metro_unique

# ============================================================
# 6. Destination Accessibility 指标
# ============================================================

# --- 6.1 到城市中心距离（多中心取最近，单位：米）---
log('[10/21] 到城市中心距离...')
city_center = gpd.read_file(SRC_GDB, layer='城市中心', columns=['站点名', 'geometry'])
if city_center.crs != grids.crs:
    city_center = city_center.to_crs(TARGET_CRS)

log(f'  城市中心: {len(city_center)} 个')
center_points = city_center.geometry.values
center_tree = STRtree(center_points)

nearest_center_dist = []
for c in centroids:
    nearest_idx = center_tree.nearest(c)
    dist = c.distance(center_points[nearest_idx])
    nearest_center_dist.append(dist)

grids['d_center'] = nearest_center_dist  # 单位：米
log(f'  mean={grids["d_center"].mean():.0f} m')

# --- 6.2 服务设施可达性（500m缓冲区POI计数 + 归一化）---
log('[11/21] 服务设施可达性...')
poi_for_access = gpd.read_file(SRC_GDB, layer='POI', columns=['bigType', 'geometry'])
if poi_for_access.crs != grids.crs:
    poi_for_access = poi_for_access.to_crs(TARGET_CRS)

service_types = [
    '购物服务', '餐饮服务', '生活服务', '医疗保健服务', '科教文化服务',
    '体育休闲服务', '政府机构及社会团体', '金融保险服务'
]
poi_srv = poi_for_access[poi_for_access['bigType'].isin(service_types)].copy()
log(f'  有效服务POI: {len(poi_srv)}')

buffer_gdf = gpd.GeoDataFrame(
    {'grid_idx': grids.index},
    geometry=centroids.buffer(500),
    crs=TARGET_CRS
)
srv_joined = gpd.sjoin(poi_srv[['geometry']], buffer_gdf, how='inner', predicate='within')
srv_counts = srv_joined.groupby('index_right').size()
grids['srv_acc'] = srv_counts.reindex(grids.index, fill_value=0).values  # 原始计数
grids['srv_norm'] = min_max_norm(grids['srv_acc'])  # 归一化 0-1
log(f'  计数: mean={grids["srv_acc"].mean():.1f}, 归一化: mean={grids["srv_norm"].mean():.4f}')

del poi_for_access, poi_srv, buffer_gdf, srv_joined

# ============================================================
# 7. 空间句法指标
# ============================================================
log('[12-15/21] 空间句法...')
syntax = gpd.read_file(SRC_GDB, layer='空间句法结果',
                       columns=['Depthmap_R', 'Integratio', 'Connectivi', 'Mean_Depth', 'geometry'])
if syntax.crs != grids.crs:
    syntax = syntax.to_crs(TARGET_CRS)

syntax_joined = gpd.sjoin(syntax, grids[['geometry']], how='inner', predicate='intersects')
syntax_agg = syntax_joined.groupby('index_right').agg({
    'Depthmap_R': 'first',
    'Integratio': 'mean',
    'Connectivi': 'mean',
    'Mean_Depth': 'mean',
})

grids['net_id'] = syntax_agg['Depthmap_R'].reindex(grids.index, fill_value=0).astype(int)
grids['integr'] = syntax_agg['Integratio'].reindex(grids.index, fill_value=0)
grids['connect'] = syntax_agg['Connectivi'].reindex(grids.index, fill_value=0)
grids['depth'] = syntax_agg['Mean_Depth'].reindex(grids.index, fill_value=0)
log(f'  整合度 mean={grids["integr"].mean():.6f}')

del syntax, syntax_joined

# ============================================================
# 8. 街景感知指标（清洗异常值）
# ============================================================
log('[16-21/21] 街景感知...')
streetview = gpd.read_file(STREETVIEW_GDB, layer='街景数据',
                           columns=['beautiful', 'boring', 'depressing', 'lively', 'safe', 'wealthy', 'geometry'])

# 清洗异常值：所有感知值应在0-1范围内
sv_cols = ['beautiful', 'boring', 'depressing', 'lively', 'safe', 'wealthy']
for col in sv_cols:
    outliers = (streetview[col] > 1).sum()
    if outliers > 0:
        log(f'  {col}: 清洗{outliers}个异常值(>1)')
        streetview[col] = streetview[col].clip(upper=1)

if streetview.crs != grids.crs:
    streetview = streetview.to_crs(TARGET_CRS)

sv_joined = gpd.sjoin(streetview, grids[['geometry']], how='inner', predicate='within')
sv_agg = sv_joined.groupby('index_right')[sv_cols].mean()

for col in sv_cols:
    grids[col] = sv_agg[col].reindex(grids.index, fill_value=0)
log(f'  beautiful mean={grids["beautiful"].mean():.4f}, depressing max={grids["depressing"].max():.4f}')

del streetview, sv_joined

# ============================================================
# 9. 输出
# ============================================================
log('输出...')
grids = grids.drop(columns=['centroid', 'grid_id', 'area_km2'])

# GeoPackage（完整字段名）
grids.to_file(OUTPUT_GPKG, driver='GPKG', encoding='utf-8')
log(f'已保存: {OUTPUT_GPKG}')

# Shapefile（英文短名，不会截断）
grids.to_file(OUTPUT_PATH, encoding='utf-8')
log(f'已保存: {OUTPUT_PATH}')

# 统计摘要
log('')
log('=' * 60)
log('字段说明')
log('=' * 60)
field_desc = {
    'poi_den': 'POI密度 (个/km²)',
    'bld_den': '建筑密度 (建筑面积/网格面积)',
    'road_den': '路网密度 (km/km²)',
    'poi_mix': 'POI功能混合度 (Shannon熵, 6功能类归并)',
    'lu_mix': '土地覆盖异质性 (Shannon熵, 8类land-cover) [字段名保留兼容]',
    'int_den': '交叉口密度 (个/km²)',
    'road_conn': '路网连通性 (交叉口/(交叉口+悬挂折点))',
    'bus_den': '公交站点密度 (个/km²)',
    'd_metro': '到最近地铁站距离 (米)',
    'd_center': '到最近城市中心距离 (米)',
    'srv_acc': '服务设施可达性 (500m缓冲区POI计数)',
    'srv_norm': '服务设施可达性-归一化 (min-max, 0-1)',
    'net_id': '空间句法网络ID',
    'integr': '整合度 (Integration)',
    'connect': '连接度 (Connectivity)',
    'depth': '深度值 (Mean Depth)',
    'beautiful': '街景-美丽',
    'boring': '街景-无聊',
    'depressing': '街景-压抑',
    'lively': '街景-活力',
    'safe': '街景-安全',
    'wealthy': '街景-富裕',
}
for col, desc in field_desc.items():
    print(f'  {col:<12} → {desc}')

log('')
log('=' * 60)
log('统计摘要')
log('=' * 60)
indicator_cols = [c for c in grids.columns if c != 'geometry']
print(grids[indicator_cols].describe().to_string())

log('')
log(f'总要素数: {len(grids)}')
log('计算完成!')
