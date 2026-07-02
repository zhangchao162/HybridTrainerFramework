import os
import math
import random
import warnings
import numpy as np
import pyarrow.parquet as pq
from torch.utils.data import IterableDataset, get_worker_info


def find_file(path, pattern='.fna.gz'):
    files = []
    if os.path.isfile(path):
        if path.endswith(pattern):
            files.append(path)
        return files

    if not os.path.isdir(path):
        return files

    for pth in os.listdir(path):
        full_subpath = os.path.join(path, pth)
        sub_files = find_file(full_subpath, pattern=pattern)
        files.extend(sub_files)
    return files


class BaseParquetDataset(IterableDataset):
    def __init__(self, parquet_dir, rank=0, world_size=1, seed=42, shuffle_buffer_size=10000, **kwargs):
        self.parquet_files = find_file(parquet_dir, '.parquet')

        if not self.parquet_files:
            raise ValueError(f"No parquet files found in {parquet_dir}!")
        if len(self.parquet_files) < world_size:
            warnings.warn(f"Dataset files < world_size. Duplicating files.")
            repeat_factor = math.ceil(world_size / len(self.parquet_files))
            self.parquet_files = (self.parquet_files * repeat_factor)

        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.epoch = 0
        self.shuffle_buffer_size = shuffle_buffer_size
        self.my_files = [f for i, f in enumerate(self.parquet_files) if i % world_size == rank]

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _get_worker_files(self):
        worker_info = get_worker_info()
        if worker_info is None:
            return self.my_files

        files_to_split = self.my_files
        if len(files_to_split) < worker_info.num_workers:
            repeat_factor = math.ceil(worker_info.num_workers / len(files_to_split))
            files_to_split = (files_to_split * repeat_factor)

        return [f for i, f in enumerate(files_to_split) if i % worker_info.num_workers == worker_info.id]

    def process_row(self, row):
        """子类需实现：将一行 pydict 数据转换为最终 sample 或返回 None"""
        raise NotImplementedError

    @property
    def get_columns(self):
        """子类需实现：返回读取 Parquet 时需要的列名列表"""
        raise NotImplementedError("Subclasses must define 'required_columns'")

    def __iter__(self):
        worker_info = get_worker_info()
        worker_id = worker_info.id if worker_info else 0

        files = self._get_worker_files()
        curr_seed = self.seed + self.rank * 1000 + self.epoch * 100 + worker_id
        random.seed(curr_seed)
        np.random.seed(curr_seed)
        random.shuffle(files)

        buffer = []
        columns = self.get_columns
        for file_path in files:
            pf = pq.ParquetFile(file_path, memory_map=True)
            rg_indices = list(range(pf.num_row_groups))
            random.shuffle(rg_indices)
            for rg_idx in rg_indices:
                table = pf.read_row_group(rg_idx, columns=columns)
                table_dict = table.to_pydict()

                for i in range(table.num_rows):
                    row = {col: [table_dict[col][i]] for col in columns}
                    sample = self.process_row(row)
                    if sample is None:
                        continue

                    buffer.append(sample)
                    if len(buffer) >= self.shuffle_buffer_size:
                        yield buffer.pop(random.randrange(len(buffer)))

        random.shuffle(buffer)
        while buffer:
            yield buffer.pop()
