import glob
import subprocess
import dask
import dask.array as da
import dask.bag as db
import numpy as np
import xarray as xr
from dask.distributed import print as dprint


def read_file_T(fasta_path):
    '''
    Extracts validity of DDH file

    param:
    fasta_path: (str) DDH file path

    return:
    time: (np.datetime64) Validity
    '''

    result = subprocess.run(["ddhr", '-b', '-es', str(fasta_path)],
                            capture_output=True, text=True, check=True)

    if (result.returncode != 0):
        raise RuntimeError(
            f"[read_file_T] failed on {fasta_path}: "
            f"{result.stderr.strip()}"
        )
        return np.datetime64('NaT')

    result = result.stdout
    start = result[0:10] + 'T' + result[11:16]
    Dnd = np.fromstring(result[17:], sep='\n')[0] # Duration in s
    time = np.datetime64(start, 's') + np.timedelta64(int(Dnd), 's')


    return time


def read_file_nd(fasta_path):
    '''
    Extracts no. of domains and levels of DDH file

    param:
    fasta_path: (str) DDH file path

    return:
    numLevel: (int) no. of levels
    numDomain: (int) no. of domains

    '''
    result = subprocess.run(["ddhr", '-d', '-n', str(fasta_path)],
                            capture_output=True, text=True, check=True)

    if (result.returncode != 0):
        raise RuntimeError(
            f"[read_file_nd] failed on {fasta_path}: "
            f"{result.stderr.strip()}"
        )
        return -1, -1

    Dnd = np.fromstring(result.stdout, sep='\n')
    numDomain = int(Dnd[0])
    numLevel = int(Dnd[1])

    return numLevel, numDomain

def read_DDH_data(path, articles, n_levels, n_domains):
    data = np.zeros([len(articles), n_levels, n_domains])
    for i, article in enumerate(articles):
        result_article = subprocess.run(["lfac", str(path), article],
                                        capture_output=True, text=True, check=True)
        if (result_article.returncode != 0):
            raise RuntimeError(
                f"[read_DDH_data] failed on {fasta_path, article}: "
                f"{result.stderr.strip()}"
            )
            return data

        data[i] = (np.fromstring(result_article.stdout, sep='\n').
                   reshape(n_levels, n_domains, order='F'))
    return data

def read_batch(files, articles, n_levels, n_domains):
    data_batch = []
    for f in files:
        data = read_DDH_data(f, articles, n_levels, n_domains)
        data_batch.append(data)

    return np.stack(data_batch, axis=0)

def check_list(articles, fasta_path):
    result = subprocess.run(["lfalaf", str(fasta_path)],
                            capture_output=True, text=True, check=True)

    result = result.stdout.split('\n')[1:]
    klist = [rk[31:] for rk in result]

    flag = True
    for article in articles:
        if article not in klist:
            print(f'ERROR [check_list]: Article {article} not valid')
            return False
    print('[check_list]: finished check')
    return flag

def search_files(input_dir, pattern):
    file_list = sorted(glob.glob(input_dir+ '/' + pattern))
    n_times = len(file_list)
    return file_list, n_times

def check_files_articles(input_dir, pattern, article_list):
    from pathlib import Path
    file_list, n_times = search_files(input_dir, pattern)

    if (not Path(article_list).is_file()):
        print(f'Cannot find {article_list}')
        return False

    with open(article_list) as file:
        articles = [line.rstrip() for line in file]

    print(f'Found {n_times} DDH files')
    if(not n_times > 0):
        return False
    n_levels, n_domains = read_file_nd(file_list[0])
    print(f'DDH files contain {n_domains} domains, of {n_levels} levels')
    if((not n_levels > 0) or (not  n_domains > 0)):
        return False
    print(f'Checking article list \"{article_list}\" ...')
    return check_list(articles, file_list[1])



def main_compute_run(_dir, _pattern, _article_list, _batchsize, _output,  _client):
    """
    Main dask launcer
    params:
    _dir:     <str> directory to search for ddh files
    _pattern: <str> ddh filename pattern to search
    _batchsize: <int> no. of files to chunked as a batch

    """

    if (not check_files_articles(_dir, _pattern, _article_list)):
        dprint('[main run] F͟a͟i͟l͟e͟d͟ ͟c͟h͟e͟c͟k͟s͟,͟ ͟w͟i͟l͟l͟ ͟N͟O͟T͟ ͟p͟r͟o͟c͟e͟e͟d͟.')
        return False
    dprint('[main run] Passed checks, proceeding')

    with open(_article_list) as file:
        articles = [line.rstrip() for line in file]
    file_list, n_times = search_files(_dir, _pattern)

    file_list = file_list[0:1000] # For testing
    n_times = len(file_list)

    n_levels, n_domains = read_file_nd(file_list[0])
    nworker=len(_client.nthreads())

    dprint("[Dask] Computing DDH validities")
    actual_times = db.from_sequence(
        file_list,
        npartitions=nworker*4
    ).map(read_file_T).compute()
    dprint("[Dask] Finished")


    # -- create zarr structure
    shape = (len(file_list), len(articles), n_levels, n_domains)
    chunks = (min(_batchsize, n_times), len(articles), n_levels, n_domains)

    dprint('[Zarr] Initializing output')
    coords={
            'time': actual_times,
            'article': articles,
            'level': np.arange(n_levels) + 1,
            'domain': np.arange(n_domains) + 1,
           }

    template = xr.DataArray(
            da.empty(
                shape,
                chunks=chunks,
                dtype='float32',
                ),
            dims=("time", "article", "level", "domain"),
            coords=coords,
            name='ddh'
            )

    dprint('[Zarr] Writing initial zarr file')
    template.to_dataset(dim='article').to_zarr(
            _output,
            mode="w",
            compute=False
            )

    # ---  saves the scheduler from pickling the entire list for every woker
    articles_future = _client.scatter(articles, broadcast=True)

    dprint(f'[Dask] Processing in {int(n_times/_batchsize):d} batches')
    tasks = []

    for start in range(0, n_times, _batchsize):
        stop =  min(start+_batchsize, n_times)
        batch = file_list[start:stop]
        current_shape = (len(batch), len(articles), n_levels, n_domains)
        d_part = dask.delayed(read_batch)(batch, articles_future, n_levels, n_domains)
        b_array = da.from_delayed(d_part, shape=current_shape, dtype='float32')

        batch_da = xr.DataArray(
                b_array,
                dims=("time", "article", "level", "domain"),
                coords={
                        "time": actual_times[start:stop],
                        "article": articles,
                        "level": np.arange(n_levels) + 1,
                        "domain": np.arange(n_domains) + 1,
                        },
                name="ddh"
                )

        tasks.append(batch_da.to_dataset(dim='article').drop_vars(['level', 'domain']).
                     to_zarr( _output, mode='r+',
                             region={'time':slice(start,stop)},
                             compute=False)
                     )
        del batch_da, b_array

    dprint('[Dask] Computing tasks')
    dask.compute(*tasks)
    dprint('[Dask] Done')
    return
