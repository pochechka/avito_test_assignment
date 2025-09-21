import sys
sys.path.extend(['../', '../../'])

import re
import os
from typing import List

import pandas as pd
from torch.utils.data import Dataset

from settings import cfg

def get_queries_list() -> List[str]:
    """
    Читает данные для задачи
    """
    with open(
        os.path.join(
            cfg['data_folder'],
            cfg['key_filename']
        ),
        "r"
    ) as handle:
        data = handle.read().splitlines()

    queries = [",".join(query.split(",")[1:]) for query in data[1:]]
    return queries

def apply_func_find_spaces_from_regex(
    row: pd.DataFrame,
    regex_pattern: str,
    include_left: bool=True,
    include_right: bool=True,
    searching_groups: bool=False
) -> pd.DataFrame:
    """
    В зависимости от параметров include_left, include_right, searching_groups ищет в
    строке row.query регулярное выражение regex_pattern. После нахождения выражения расставляет в
    строке row.query пробелы вокруг него: слева если include_left и справа если include_right.
    Индексы добавленных пробелов добавляются в поле row.predicted_positions. Также, если
    searching_groups, в силу другой механики работы re, механизм осуществляется иначе.

    :param row: строка датафрейма c полями query, predicted_positions
    :param regex_pattern: регулярное выражение, которое требуется найти
    :param include_left: учитывать ли пробел слева от регулярного выражения
    :param include_right: учитывать ли пробел справа от регулярного выражения
    :param searching_groups: включать ли режим поиска re по группам - в зависимости от регулярного выражения
    :return: строка датафрейма с полями predicted_positions' - с индексами добавленных пробелов и
    spaced_query - измененными запросом query с пробелами
    """
    query = row['query']

    where_to_search = []
    if include_left:
        where_to_search.append("left")
    if include_right:
        where_to_search.append("right")

    current_matches_list = []

    for match in re.finditer(regex_pattern, query):

        if searching_groups:  # если ищем по группам
            matched_groups = [content for content in [j for j in match.groups() if j is not None]]
            for matched_group in matched_groups:

                for place in where_to_search:
                    if place == "left":
                        assumed_match = query.find(matched_group)  # индекс потенциального пробела
                    else:
                        assumed_match = query.find(matched_group) + len(matched_group)  # индекс потенциального пробела

                    if (
                        (0 < assumed_match < len(query))  # избегаем корнер-кейсов
                        and
                        (query[assumed_match] not in ('.', ','))  # избегаем корнер-кейсов
                    ):
                        current_matches_list.append(
                            assumed_match
                        )

        else:  # если ищем по обычному выражению
            for place in where_to_search:
                if place == "left":
                    assumed_match = match.start()  # индекс потенциального пробела
                else:
                    assumed_match = match.end()  # индекс потенциального пробела

                if (
                        (0 < assumed_match < len(query))  # избегаем корнер-кейсов
                        and
                        (query[assumed_match] not in ('.', ','))  # избегаем корнер-кейсов
                ):
                    current_matches_list.append(
                        assumed_match
                    )

    row['predicted_positions'] = list(  # добавляем в список индексов пробелов новые
        set(
            row['predicted_positions']
            +
            current_matches_list
        )
    )

    row['spaced_query'] = "".join(  # собираем запрос с пробелами
        sum(
            [
                [" ", character]
                if i in row['predicted_positions'] else [character]
                for i, character in enumerate(query)
            ],
            []
        )
    )

    return row

def apply_func_align_original_and_modified_queries_by_spaces(
    row: pd.DataFrame,
    modified_query_col_name: str="spaced_query",
    aligned_spaces_indices_col_name: str='predicted_positions'
) -> pd.DataFrame:
    """
    Выравнивает модифицированный(как с добавленными пробелами, так и возможно с измененным набором символов)
    запрос с оригинальным, возвращая индексы пробелов, которые отличают измененный запрос от оригинального.
    Если запросы отличаются помимо добавленных пробелов, выделяет такие выравнивающие индексы, начиная с левого
    конца оригинального запроса до тех пор, пока подстрока совпадает, далее терминируется.
    TODO: можно добавить также логику поиска по подстрокам токенов сплита измененного запроса,
     так получится достать больше правильных индексов

    :param row: строка датафрема с полями query, modified_query_col_name, aligned_spaces_indices_col_name
    :param modified_query_col_name: название поля, содержащего модифицированный запрос,
     который нужно выровнять с оригинальным. Тип поля - str.
    :param aligned_spaces_indices_col_name: название поля, куда нужно сохранить индексы пробелов выравнивания.
    Тип поля - str.
    :return: строка датафрейма с полем aligned_spaces_indices_col_name, в котором хранятся индексы пробелов выравнивания
    """
    original_query, modified_query = (
        row['query'].lower(),
        row[modified_query_col_name].lower()
    )
    spaces_indices_list = []

    if original_query.lower() == modified_query.replace(" ", "").lower():  # если запросы отличаются только пробелами
        for i in range(len(original_query)):
            if (  # если символ с учетом сдвига по найденным пробелам совпадает, пробел не нужно добавлять
                original_query[i].lower()
                ==
                modified_query[i + len(spaces_indices_list)].lower()
            ):
                pass
            else:  # если символы отличаются, они отличаются по сдвигу пробела, его нужно добавить
                spaces_indices_list.append(i)
    else:  # если запросы не отличаются только пробелами, проводим частичное выравнивание
        approved_query_part = ""
        for token in modified_query.split():
            if original_query.startswith(approved_query_part + token):
                approved_query_part += token
                spaces_indices_list.append(len(approved_query_part))

    row[aligned_spaces_indices_col_name] = sorted(list(set(spaces_indices_list)))

    return row

def apply_func_fix_spaced_query_extra_rules(
    row: pd.DataFrame,
    apply_rules_col_name: str="spaced_query",
) -> pd.DataFrame:
    """
    Применяет специальные правила насчет пробелов вокруг пунктуации.
    Есть три группы пунктуации, которые указаны в settings.py:
    - Пунктуация, вокруг которой не должно быть пробелов
    - Пунктуация, пробел вокруг которой должен быть только справа
    - Пунктуация, пробел вокруг которой должен быть только слева

    Таким образом, получая на вход запрос query, он изменяет его так, чтобы пробелы для каждого символа соответствующей
    пунктуации соответствовали этим логическим правилам.

    Паттерн (?![{re.escape(cfg["all_groups"])}]) отвечает за обработку случаев, когда два символа пунктуации соседствуют
    друг с другом, в таком случае пробел не нужно проставлять.

    :param row: строка датафрейма с полем apply_rules_col_name, к которой нужно применить логику пробелов пунктуации
    :param apply_rules_col_name: название поля, к которому нужно применить логику пробелов пунктуации. Тип поля - str.
    :return: строка датафрейма, в которой к полю apply_rules_col_name применены правила пробелов пунктуации
    """
    spaced_query = row[apply_rules_col_name]

    fixed_spaced_query = re.sub(  # вокруг пунктуации первой группы убираем пробелы
        (
            rf'(?![{re.escape(cfg["all_groups"])}])\s*'
            rf'([{re.escape(cfg["group_1"])}])'
            rf'\s*(?![{re.escape(cfg["all_groups"])}])'
        ),
        r'\1',
        spaced_query
    )
    fixed_spaced_query = re.sub(  # вокруг пунктуации второй группы оставляем/добавляем пробелы только справа
        (
            rf'\s*'
            rf'([{re.escape(cfg["group_2"])}])'
            rf'\s*(?![{re.escape(cfg["all_groups"])}])'
        ),
        r'\1 ',
        fixed_spaced_query
    )
    fixed_spaced_query = re.sub(  # вокруг пунктуации третьей группы оставляем/добавляем пробелы только слева
        (
            rf'(?![{re.escape(cfg["all_groups"])}])\s*'
            rf'([{re.escape(cfg["group_3"])}])'
            rf'\s*'
        ),
        r' \1',
        fixed_spaced_query
    )
    fixed_spaced_query = re.sub(  # вокруг пунктуации четвертой группы оставляем/добавляем пробелы только вокруг
        (
            rf'\s*'
            rf'([{re.escape(cfg["group_4"])}])'
            rf'\s*'
        ),
        r' \1 ',
        fixed_spaced_query
    )
    fixed_spaced_query = re.sub(  # косметическая обработка случая лишних пробелов
        r'\s+',
        ' ',
        fixed_spaced_query
    ).strip()

    row[apply_rules_col_name] = fixed_spaced_query

    return row

class SpellerDataset(Dataset):
    """
    Игрушечный датасет для обертки данных в DataLoader
    Подает данные из датафрейма df построчно.
    """
    def __init__(self, df):
        self.df = df.values

    def __getitem__(self, idx):
        return self.df[idx][0]

    def __len__(self):
        return len(self.df)