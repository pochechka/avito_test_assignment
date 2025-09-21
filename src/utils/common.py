import sys
sys.path.extend(['../', '../../'])

import os
import pickle

import pandas as pd

from settings import cfg

def read_data(
    file_name: str,
    is_csv: bool=False
):
    """
    Читает данные в дефолтной директории для данных - cfg['data_folder']
    По умолчанию работает с pickle файлами(которые обладают значительными плюсами),
    но при изменении поля is_csv способен читать .csv

    :param file_name: название файла без указания формата, который хранится в cfg['data_folder'] и нужно прочитать
    :param is_csv: желаемый к прочтению файл - формата .csv?
    :return: в общем случае любой обьект, благодаря способности .pickle бинаризировать любой обьект
    """
    if is_csv:
        df = pd.read_csv(
            os.path.join(
                cfg['data_folder'],
                f'{file_name}' + '.csv'
            )
        )
    else:
        with open(
            os.path.join(
                cfg['data_folder'],
                f'{file_name}' + '.pickle'
            ),
            'rb'
        ) as handle:
            df = pickle.load(handle)
    return df


def dump_data(
    object,
    file_name,
    is_csv=False
) -> None:
    """
    Загружает данные в дефолтную директорию для данных - cfg['data_folder']
    По умолчанию работает с pickle файлами(которые обладают значительными плюсами),
    но при изменении поля is_csv способен загружать .csv

    :param object: обьект, который требуется выгрузить куда-либо
    :param file_name: название файла без указания формата, который хранится в cfg['data_folder'] и нужно выгрузить
    :param is_csv: желаемый к прочтению файл - формата .csv?
    :return: None
    """
    os.makedirs(  # создаем директорию для выгрузки если его не существует
        '/'.join(
            os.path.join(
                cfg['data_folder'],
                f'{file_name}'
            ).split('/')[:-1]
        ),
        exist_ok=True
    )

    if is_csv:
        object.to_csv(
            os.path.join(
                cfg['data_folder'],
                f'{file_name}' + '.csv'
            ),
            index=False
        )
    else:
        with open(
            os.path.join(
                cfg['data_folder'],
                f'{file_name}' + '.pickle'
            ),
            'wb'
        ) as handle:
            pickle.dump(object, handle, protocol=pickle.HIGHEST_PROTOCOL)