"""Download public notebook sources/outputs as data, without running their code."""

import argparse
import hashlib
import json
import shutil
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


ROOT = Path(__file__).resolve().parent
NOTEBOOKS = (
    ('sacuscreed/public-merge', 141363),
    ('hanifnoerrofiq/santa-2026-elf-calculator-verified-portfolio', 141363),
    ('romanrozen/santa-2026-icefire-strong-start', 141363),
    ('nilanjansaha123/best-of-public-elf-optimizer', 141369),
    ('lightningv08/santa-2026-shared-intermediates-cuda-cofactors', 141369),
    ('avazaku/elf-calc-cross-trace-milp-arithmetic-cuts', 141376),
)


def download(work):
    warnings.filterwarnings('ignore', message='urllib3 .*')
    sys.path.insert(0, str(ROOT / '.publicdeps'))
    from kagglesdk import KaggleClient
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest, ApiListKernelFilesRequest
    import kagglehub

    def fetch(item):
        ref, score, pin = item
        owner, slug = ref.split('/')
        req = ApiGetKernelRequest()
        req.user_name, req.kernel_slug = owner, slug
        if pin:
            req.version_number = pin
        with KaggleClient() as client:
            api = client.kernels.kernels_api_client
            x = api.get_kernel(req)
            m = x.metadata
            if m.is_private:
                raise ValueError('Expected public notebook')
            version = pin or m.current_version_number
            files = None
            try:
                request = ApiListKernelFilesRequest()
                request.user_name, request.kernel_slug = owner, slug
                public_files = api.list_kernel_files(request).to_dict().get('files', [])
                files = [f.get('name') for f in public_files]
            except Exception as exc:
                print(f'{owner}: file list unavailable ({type(exc).__name__})', flush=True)

        out = work / (owner + '-' + str(version))
        out.mkdir(parents=True, exist_ok=False)
        source = x.blob.source
        (out / 'source.ipynb').write_text(source, encoding='utf-8')
        meta = {'ref': ref, 'public_score': score, 'version': version, 'title': m.title,
                'kernel_id': m.id, 'datasets': m.dataset_data_sources, 'notebooks': m.kernel_data_sources,
                'competition_data': m.competition_data_sources,
                'output_files_listed': files, 'machine_shape': m.machine_shape}
        for filename in dict.fromkeys(['submission.csv', *(f for f in files or [] if f and f.rsplit('/', 1)[-1].lower() == 'submission.csv')]):
            try:
                downloaded = Path(kagglehub.notebook_output_download(f'{ref}/versions/{version}', filename,
                                                                   output_dir=str(out / 'outputs')))
                if not downloaded.is_file() or downloaded.stat().st_size > 30_000_000:
                    raise ValueError('Unexpected submission artifact')
                path = out / 'submission.csv'
                shutil.copyfile(downloaded, path)
                meta['output_path'] = filename
                meta['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
                break
            except Exception as exc:
                print(f'{owner}: version {version} {filename} {type(exc).__name__}', flush=True)
        (out / 'metadata.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
        print(json.dumps(meta, ensure_ascii=False), flush=True)

    refs = [(r,s,None) for r,s in NOTEBOOKS] if not work.refs else [
        (text.split('@')[0], None, int(text.split('@')[1]) if '@' in text else None)
        for text in work.refs]
    with ThreadPoolExecutor(max_workers=6) as pool:
        def task(item):
            try:
                fetch(item)
            except Exception as exc:
                print(item[0], 'public source unavailable', type(exc).__name__, flush=True)
        list(pool.map(task, refs))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('refs', nargs='*')
    args = cli.parse_args()
    # Keep downloads out of the frozen portfolio and never overwrite an artifact.
    args.out.mkdir(parents=True, exist_ok=True)
    class Work:
        refs = args.refs
        def __truediv__(self, other):
            return args.out / other
    download(Work())
