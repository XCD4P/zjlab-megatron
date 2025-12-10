import json
from collections import OrderedDict
import argparse

def merge_perfetto_files(files,output_file):
    ''' merge N perfetto files into one '''
    # read the perfetto files
    data = []
    for file in files:
        with open(file, 'r') as f:
            content = json.load(f, object_hook=OrderedDict)
            if isinstance(content, list):
                # 如果文件内容是列表，将其转换为字典
                content = {'traceEvents': content}
            elif 'traceEvents' not in content:
                # 如果文件内容是字典但没有 'traceEvents' 键，跳过该文件
                print(f"Warning: File {file} does not contain 'traceEvents' key. Skipping.")
                continue
            data.append(content)
    
    # merge the data to first file
    merged_data = {'traceEvents': []}
    for d in data:
        trace_events = d['traceEvents']
        merged_data['traceEvents'].extend(trace_events)

    '''
    #merged_data['traceEvents'].sort(key=lambda event: event['ts']) 
    #merged_data['traceEvents'].sort(key=lambda event: event['ts'])

        # filter out events that do not have 'ts' key
    merged_data['traceEvents'] = [event for event in merged_data['traceEvents'] if 'ts' in event]

    # sort the merged traceEvents by timestamp
    merged_data['traceEvents'].sort(key=lambda event: event['ts'])
    '''

    # write the merged data
    print(f'write the merged data to {output_file}')
    with open(output_file, 'w') as f:
        json.dump(merged_data, f, indent=2)

    

def main():
    ''' main function '''
    parser = argparse.ArgumentParser(description="merge multiple trace files and write to a single trace file.")
    parser.add_argument('-i', '--input', nargs='+', required=True, help='Input files')
    parser.add_argument('-o', '--output', required=True, help='Output file')
    args = parser.parse_args()

    # 获取输入文件列表和输出文件名
    input_files = args.input
    output_file = args.output
    merge_perfetto_files(input_files,output_file)

if __name__ == '__main__':
    main()