import zarr
import fsspec

url = 'https://data.aws.ash2txt.org/samples/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0'

# 方法5: FSStore with mode
print('方法5: FSStore with mode')
try:
    from zarr.storage import FSStore
    store = FSStore(url, mode='r')
    vol = zarr.open_array(store, mode='r')
    print(f'  成功: {vol.shape}')
except Exception as e:
    print(f'  失败: {e}')

# 方法6: 直接用 fsspec 打开然后传给 zarr
print('\n方法6: fsspec.open + zarr')
try:
    mapper = fsspec.get_mapper(url)
    print(f'  mapper keys: {list(mapper.keys())[:3]}')
    vol = zarr.open_array(mapper)
    print(f'  成功: {vol.shape}')
except Exception as e:
    print(f'  失败: {e}')

# 方法7: 检查 mapper 内容
print('\n方法7: 检查 mapper')
try:
    mapper = fsspec.get_mapper(url)
    print(f'  type: {type(mapper)}')
    print(f'  .zarray exists: {".zarray" in mapper}')
    if '.zarray' in mapper:
        print(f'  .zarray content: {mapper[".zarray"][:100]}')
except Exception as e:
    print(f'  失败: {e}')
