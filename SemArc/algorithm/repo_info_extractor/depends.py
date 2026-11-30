import hashlib
import logging
import json
import pickle
from pathlib import Path

import networkx as nx

from algorithm.cache_manager import cache_depends_info, get_cached_depends_info

logger = logging.getLogger(__name__)

def parse_depends_db(db_file_path, node_file_list=None, edge_types = None):
    def find_parent_file(id, node_dict, known_parent = None):
        str_id = str(id)
        if node_dict[str_id]['type'] == "File":
            par = node_dict[str_id]['name']
        elif node_dict[str_id]['parentId'] == -1:
            return -1
        elif known_parent != None and str_id in known_parent:
            return known_parent[str_id]
        else:
            par = find_parent_file(node_dict[str(id)]['parentId'], node_dict)   
        if known_parent != None:         
            known_parent[str(id)] = par
        return par
    known_parent = {}
    if node_file_list != None:
        node_file_set = set(node_file_list)
    with open(db_file_path) as fp:
        db_json = json.load(fp)
    node_dict = {}
    for i, n in enumerate(db_json['nodes']):
        node_dict[str(n['id'])] = db_json['nodes'][i]
    ret_dict = {}
    # for t in edge_types:
    #     ret_dict[t] = 0
    for e in db_json['edges']:
        if edge_types == None or e['type'] in edge_types:
            if e['type'] not in ret_dict:
                ret_dict[e['type']] = {}
            start_file = find_parent_file(e['from'], node_dict, known_parent)
            end_file = find_parent_file(e['to'], node_dict, known_parent)
            for f in [start_file, end_file]:
                assert f != -1
                if node_file_list != None and (start_file not in node_file_set or end_file not in node_file_set):
                    continue
            edge_key = (start_file, end_file)
            if edge_key not in ret_dict[e['type']]:
                ret_dict[e['type']][edge_key] = [start_file, end_file, 0]
            ret_dict[e['type']][edge_key][2] += 1
    for k in ret_dict:
        ret_dict[k] = list(ret_dict[k].values())
    return ret_dict


def parse_depends_db_func_pub(db_file_path):
    if isinstance(db_file_path, str):
        with open(db_file_path, 'rb') as f:
            data = pickle.load(f)
    else:
        data = db_file_path
    obj2id = {(fn,fn, 'file'):i for i, fn in enumerate(data['variables'])}
    # id2info = {i:{'file':fn, 'func_id':None, 'object':None, 'line':None, 'type':'file'} for i, fn in enumerate(data['variables'])}
    id2info = {i:{'file':fn, 'func_id':None, 'type':'file', 'object':None} for i, fn in enumerate(data['variables'])}
    # id2fn = {i:fn for i, fn in enumerate(data['variables'])}

    edge_dict = {}
    for file_dep in data['cells']:
        src_fid, dst_fid = file_dep['src'], file_dep['dest']
        # if src_fid == dst_fid:
        #     for e in file_dep['details']:
        #         if e['type'] == 'Contain':
        #             a = 1
        #         pass
        for e in file_dep['details']:
            src_key = (e['src']['file'], e['src']['object'], e['src']['type'])
            dst_key = (e['dest']['file'], e['dest']['object'], e['dest']['type'])
            for key in [src_key, dst_key]:
                obj2id.setdefault(key, len(obj2id))
            src_id, dst_id = obj2id[src_key], obj2id[dst_key]
            edge_dict.setdefault(e['type'], {}).setdefault((src_id, dst_id), 0)
            edge_dict[e['type']][(src_id, dst_id)] += 1
            # id2info.setdefault(src_id, 
            #     {'file':e['src']['file'], 'func_id':None, 'object':e['src']['object'], 'line':e['src']['lineNumber'], 'type':e['src']['type']})
            # id2info.setdefault(dst_id,
            #     {'file':e['dest']['file'], 'func_id':None, 'object':e['dest']['object'], 'line':e['dest']['lineNumber'], 'type':e['dest']['type']})
            id2info.setdefault(src_id, 
                {'file':e['src']['file'], 'func_id':None, 'type':e['src']['type'], 'object':e['src']['object']})
            id2info.setdefault(dst_id,
                {'file':e['dest']['file'], 'func_id':None, 'type':e['dest']['type'], 'object':e['dest']['object']})
            # func
            # TODO: propagate func info
            if e['src']['type'] in ['function', 'functionimpl']:
                id2info[src_id]['func_id'] = src_id
            if e['dest']['type'] in ['function', 'functionimpl']:
                id2info[dst_id]['func_id'] = dst_id
            if e['type'] == 'Implement' and e['src']['type'] ==  'functionimpl':
                id2info[dst_id]['func_id'] = src_id
                # assert src_id == id2info[src_id]['func_id']
            if src_fid == dst_fid and e['type'] == 'Use' and e['src']['type'] in ['function', 'functionimpl'] and e['dest']['type'] == 'var':
                id2info[dst_id]['func_id'] = src_id
                
    return edge_dict, id2info

def parse_depends_pub_to_file_dep_graph(db_file_path):
    with open(db_file_path, 'rb') as f:
        data = pickle.load(f)
    id2fn = {i:fn for i, fn in enumerate(data['variables'])}
    nodes = data['variables']
    edges = []
    for file_dep in data['cells']:
        src_fid, dst_fid = file_dep['src'], file_dep['dest']
        edges.append((id2fn[src_fid], id2fn[dst_fid]))
    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    G.add_edges_from(edges)
    
    return G

def mdg2graph(mdg_file):
    di_graph = nx.DiGraph()
    with open(mdg_file) as fp:
        for line in fp:
            splitted_line = line.split()
            if len(splitted_line) == 3 and splitted_line[0] == 'depends':
                src = splitted_line[1]
                des = splitted_line[2]
                # nodes will be automatically added
                di_graph.add_edge(src, des)
            elif len(splitted_line) != 0:
                logger.warning(f"Unknown line in {mdg_file}: {line.rstrip()}")
    return di_graph


def normalize_dependency_paths(graph, source_root):
    """Keep internal Depends edges and use SemArc's repo-relative file names."""
    root = Path(source_root).resolve()

    def relative_path(name):
        path = Path(name.replace("\\", "/"))
        if not path.is_absolute():
            path = root / path
        try:
            relative = path.resolve().relative_to(root)
        except ValueError:
            return None
        return relative.as_posix() if (root / relative).is_file() else None

    variables = []
    index_map = {}
    for old_index, name in enumerate(graph['variables']):
        relative = relative_path(name)
        if relative is not None:
            index_map[old_index] = len(variables)
            variables.append(relative)
    if graph['variables'] and not variables:
        raise ValueError(f"No Depends graph paths matched the source files in {root}")

    cells = []
    for cell in graph['cells']:
        if cell['src'] not in index_map or cell['dest'] not in index_map:
            continue
        details = []
        for dependency in cell['details']:
            src = relative_path(dependency['src']['file'])
            dst = relative_path(dependency['dest']['file'])
            if src is not None and dst is not None:
                details.append({
                    **dependency,
                    'src': {**dependency['src'], 'file': src},
                    'dest': {**dependency['dest'], 'file': dst},
                })
        cells.append({
            **cell, 'src': index_map[cell['src']], 'dest': index_map[cell['dest']],
            'details': details,
        })
    return {**graph, 'variables': variables, 'cells': cells}


def generate_and_parse_dependency_pub(src_path, prj_name, prj_id, result_folder,
                                      prj_lang, cache_dir, dependency_json=None):
    if dependency_json is None and prj_name != 'bash-4.2':
        raise ValueError('Supply --dependency-json for projects other than the bundled Bash demo')
    graph_path = Path(dependency_json or 'ext_tools/enre/bash/bash_out_depends.json')
    graph_bytes = graph_path.read_bytes()
    graph_sha = hashlib.sha256(graph_bytes).hexdigest()
    cache_inputs = (str(Path(src_path).resolve()), prj_name, prj_id, prj_lang, graph_sha)
    cached = get_cached_depends_info(cache_inputs, cache_dir)
    if cached is not None:
        return {name: record['path'] for name, record in cached.items()}

    graph = json.loads(graph_bytes)
    if dependency_json is not None:
        graph = normalize_dependency_paths(graph, src_path)
    edges, nodes = parse_depends_db_func_pub(graph)
    parsed_folder = Path(result_folder) / graph_sha
    parsed_folder.mkdir(parents=True, exist_ok=True)
    outputs = {
        'dep_result': (f'{prj_name}-file.pkl', graph),
        'edges_dict_func': ('edges_dict_func.pkl', edges),
        'id2node_info': ('id2node_info.pkl', nodes),
    }
    paths = {}
    for key, (filename, value) in outputs.items():
        output = parsed_folder / filename
        with output.open('wb') as file:
            pickle.dump(value, file)
        paths[key] = str(output)
    cache_depends_info(cache_inputs, paths, cache_dir)
    return paths
