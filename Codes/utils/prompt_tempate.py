import csv
from collections import defaultdict

# 全局缓存：边数据索引和邻居查找结果
_edge_cache = {}
_neighbor_cache = {}

def find_user_neighbors(file_path, user_id, n):
    """
    优化版本：使用索引加速邻居查找
    """
    global _edge_cache, _neighbor_cache
    
    # 检查缓存
    cache_key = (file_path, user_id, n)
    if cache_key in _neighbor_cache:
        return _neighbor_cache[cache_key]
    
    # 如果边数据索引不存在，建立索引
    if file_path not in _edge_cache:
        neighbors_dict = defaultdict(set)
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                reader = csv.DictReader(file)
                for row in reader:
                    # 只保留 following / followers 关系
                    if row['relation'] in ['following', 'followers']:
                        source_id = row['source_id']
                        target_id = row['target_id']
                        # 建立双向索引
                        neighbors_dict[source_id].add(target_id)
                        neighbors_dict[target_id].add(source_id)
                _edge_cache[file_path] = neighbors_dict
        except Exception as e:
            print(f"An error occurred while building index: {e}")
            return []
    
    # 从索引中查找邻居
    neighbors_dict = _edge_cache[file_path]
    neighbors = list(neighbors_dict.get(user_id, set()))[:n]
    
    # 缓存结果
    _neighbor_cache[cache_key] = neighbors
    
    return neighbors
    
def llama_prompt(user_info, neighbor_infos):
    user_prompt = f"You are using the social media Twitter. Here is the discription about you: {user_info['description']}.\n"
    neighbor_info_prompts = {}
    for i in range(len(neighbor_infos)):
        neighbor_info_prompt = neighbor_infos[i]['description']
        neighbor_info_prompts[f"Neighbor {i+1}"] = neighbor_info_prompt
    user_prompt += f"Additionally, you also know information about several of your neighbors in the social network (i.e., users with whom you have a following or followed-by relationship): {neighbor_info_prompts}\n"
    user_prompt += "Now, based on the above information, please generate several tweets. The topics are unrestricted, but they should fully showcase your personal characteristics and integrate into the online community."
    total_prompt = f"[INST]{user_prompt}[/INST]"
    
    return total_prompt