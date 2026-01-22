"""
EXECUTION ORDER: Step 2b (can run in parallel with Step 2a)

Process text-only diagnosis patients (second type).
Extracts diagnosis text from Word documents and creates tooth_chart_results.jsonl.
Outputs to /home/qianli/data/merged/<patient>/extracted_diagnosis_test/
"""
import zipfile
import re
import os
import json
from xml.etree import ElementTree as ET
from find_text_only_diagnosis import find_text_only_diagnosis


def build_quadrant_dicts_from_labels(labels):
    """
    Build a list of 4 dictionaries (UL, UR, LL, LR) from teeth labels or ranges.
    - Uses transform_teeth_labeling to convert to codes like '0A', '16'.
    - Each affected tooth maps to empty string "" (no surface info in text-only docs).
    """
    quadrants = [dict() for _ in range(4)]
    for item in labels:
        for nl in transform_teeth_labeling(item):
            quadrant_idx = int(nl[0])
            tooth_key = nl[1]
            if tooth_key in {'A', 'B', 'C', 'D', 'E', '6'}:
                quadrants[quadrant_idx][tooth_key] = ""
    return quadrants


def append_symptom_to_jsonl(symptom_text, quadrant_dicts, jsonl_path):
    """
    Append one JSONL-style line as { symptom_text: quadrant_dicts } to a .jsonl file.
    """
    os.makedirs(os.path.dirname(jsonl_path), exist_ok=True)
    entry = {symptom_text: quadrant_dicts}
    with open(jsonl_path, 'a', encoding='utf-8') as f:
        json.dump(entry, f, ensure_ascii=False)
        f.write('\n')


def transform_teeth_labeling(old_label):
    """Transform numbered teeth labeling into new format."""
    old_label = str(old_label).strip()
    
    def transform_single_tooth(tooth_str):
        if len(tooth_str) != 2 or not tooth_str.isdigit():
            raise ValueError(f"Invalid tooth format: {tooth_str}")
        
        quadrant_digit = int(tooth_str[0])
        position_digit = int(tooth_str[1])
        
        quadrant_mapping = {5: 0, 6: 1, 7: 2, 8: 3}
        if quadrant_digit not in quadrant_mapping:
            raise ValueError(f"Invalid quadrant digit: {quadrant_digit}")
        
        new_quadrant = quadrant_mapping[quadrant_digit]
        
        if position_digit == 6:
            new_position = "6"
        elif 1 <= position_digit <= 5:
            new_position = chr(ord('A') + position_digit - 1)
        else:
            raise ValueError(f"Invalid position digit: {position_digit}")
        
        return f"{new_quadrant}{new_position}"
    
    if '-' in old_label:
        parts = old_label.split('-')
        if len(parts) != 2:
            raise ValueError(f"Invalid range format: {old_label}")
        
        start_tooth = parts[0].strip()
        end_tooth = parts[1].strip()
        
        if start_tooth[0] != end_tooth[0]:
            raise ValueError(f"Range must be within same quadrant: {old_label}")
        
        start_pos = int(start_tooth[1])
        end_pos = int(end_tooth[1])
        
        if start_pos > end_pos:
            raise ValueError(f"Invalid range order: {old_label}")
        
        result = []
        for pos in range(start_pos, end_pos + 1):
            tooth_str = start_tooth[0] + str(pos)
            new_tooth = transform_single_tooth(tooth_str)
            result.append(new_tooth)
        
        return result
    else:
        return [transform_single_tooth(old_label)]


def parse_diagnosis_text_segmented(diagnosis_text):
    """
    Parse symptoms and their teeth by segmenting the text between consecutive symptoms.
    Handles multiple instances of the same symptom by combining their teeth.
    """
    diagnosis_terms = [
        '深龋', '中龋', '浅龋', '牙髓炎', '根尖周炎', '残根', '残冠',
        '乳牙早失', '融合牙', '牙齿先天缺失', '深窝沟', '可复性牙髓炎',
        '不可复性牙髓炎', '慢性牙髓炎', '外院治疗术后', '先天缺牙',
        '埋藏多生牙', '尖周炎'
    ]

    term_alt = "|".join(map(re.escape, diagnosis_terms))
    symptom_regex = re.compile(rf'({term_alt})(?:（[^）]*）)?')
    teeth_regex = re.compile(r'(\d{2}(?:-\d{2})?)(?=牙)')

    matches = list(symptom_regex.finditer(diagnosis_text))
    symptoms_ordered = []
    symptom_teeth_map = {}

    prev_end = 0
    for m in matches:
        base_term = m.group(1)
        segment = diagnosis_text[prev_end:m.start()]
        prev_end = m.end()

        segment_teeth = teeth_regex.findall(segment)

        # Add to symptoms list (preserves order and duplicates)
        symptoms_ordered.append(base_term)
        
        # Combine teeth for the same symptom (don't overwrite)
        if base_term in symptom_teeth_map:
            # Add new teeth to existing list, avoiding duplicates
            for tooth in segment_teeth:
                if tooth not in symptom_teeth_map[base_term]:
                    symptom_teeth_map[base_term].append(tooth)
        else:
            # First occurrence of this symptom
            symptom_teeth_map[base_term] = segment_teeth.copy()

    return symptoms_ordered, symptom_teeth_map


def process_text_only_diagnosis(folder_path, output_base_dir):
    """Process a single folder with text-only diagnosis."""
    print(f"Processing: {folder_path}")
    
    # Extract diagnosis texts
    docx_path = os.path.join(folder_path, "病历.docx")
    if not os.path.exists(docx_path):
        print(f"File not found: {docx_path}")
        return None
    
    try:
        with zipfile.ZipFile(docx_path, 'r') as docx_zip:
            xml_content = docx_zip.read('word/document.xml').decode('utf-8')
            root = ET.fromstring(xml_content)
            
            in_diagnosis = False
            diagnosis_texts = []
            number_pattern = re.compile(r'^\d+\.$')
            diagnosis_end_pattern = re.compile(r'治疗计划|医嘱|处置意见')
            
            for elem in root.iter():
                tag = elem.tag.split('}', 1)[-1] if '}' in elem.tag else elem.tag
                text = elem.text.strip() if elem.text and elem.text.strip() else ''
                
                if not in_diagnosis and "诊断" in text:
                    in_diagnosis = True
                    continue
                    
                if in_diagnosis and diagnosis_end_pattern.search(text):
                    in_diagnosis = False
                    break
                    
                if not in_diagnosis:
                    continue
                
                if tag == 't' and text and not number_pattern.match(text) and text not in ["", "、", "。"]:
                    diagnosis_texts.append(text)
            
            if not diagnosis_texts:
                print("No diagnosis texts found")
                return None
            
            # Combine all diagnosis texts
            full_diagnosis_text = "".join(diagnosis_texts)
            print(f"Full diagnosis text: {full_diagnosis_text}")
            
            # Parse symptoms and teeth
            symptoms, symptom_teeth = parse_diagnosis_text_segmented(full_diagnosis_text)
            print(f"Found symptoms: {symptoms}")
            print(f"Symptom-teeth mapping: {symptom_teeth}")
            
            # Create unified output directory structure
            folder_name = os.path.basename(folder_path)
            output_dir = os.path.join(output_base_dir, folder_name, "extracted_diagnosis_test")
            os.makedirs(output_dir, exist_ok=True)
            
            # Write symptoms to txt file
            txt_file = os.path.join(output_dir, "diagnosis_groups.txt")
            with open(txt_file, 'w', encoding='utf-8') as f:
                for symptom in symptoms:
                    f.write(f"{symptom}\n")
            
            print(f"Diagnosis groups saved to: {txt_file}")
            
            # Save JSONL-style lines (one per symptom) into a .jsonl file
            json_file = os.path.join(output_dir, "tooth_chart_results.jsonl")
            # Clear existing file to avoid mixing runs
            if os.path.exists(json_file):
                os.remove(json_file)
            
            for symptom in symptoms:
                teeth_labels = symptom_teeth.get(symptom, [])
                quadrant_dicts = build_quadrant_dicts_from_labels(teeth_labels)
                append_symptom_to_jsonl(symptom, quadrant_dicts, json_file)
            
            print(f"Tooth chart results saved to: {json_file}")
            
            return {
                'folder_name': folder_name,
                'symptoms': symptoms,
                'symptom_teeth': symptom_teeth,
                'txt_file': txt_file,
                'json_file': json_file
            }
            
    except Exception as e:
        print(f"Error processing {docx_path}: {e}")
        return None


def process_all_text_only_diagnosis():
    """Main function to process all text-only diagnosis cases."""
    main_folder = "/data/training_data/AI_Caries_raw_data"
    output_base_dir = "/home/qianli/data/merged"
    
    # Create output directory
    os.makedirs(output_base_dir, exist_ok=True)
    
    subfolders = [f.name for f in os.scandir(main_folder) if f.is_dir()]
    subfolders.sort()
    
    text_only_diagnosis_folders = []
    processed_count = 0
    
    print(f"Found {len(subfolders)} subfolders to check")
    print("=" * 80)
    
    for subfolder in subfolders:
        folder_path = os.path.join(main_folder, subfolder)
        print(f"Checking folder: {subfolder}")
        
        # Check if this folder has text-only diagnosis
        if find_text_only_diagnosis(folder_path):
            text_only_diagnosis_folders.append(folder_path)
            print(f"✓ Found text-only diagnosis in: {subfolder}")
            
            # Process this folder
            result = process_text_only_diagnosis(folder_path, output_base_dir)
            if result:
                processed_count += 1
                print(f"✓ Successfully processed: {subfolder}")
            else:
                print(f"✗ Failed to process: {subfolder}")
        else:
            print(f"✗ No text-only diagnosis found in: {subfolder}")
    
    print("\n" + "=" * 80)
    print("FINAL SUMMARY")
    print("=" * 80)
    print(f"Total folders checked: {len(subfolders)}")
    print(f"Text-only diagnosis folders found: {len(text_only_diagnosis_folders)}")
    print(f"Successfully processed: {processed_count}")
    print(f"Output directory: {output_base_dir}")
    
    return text_only_diagnosis_folders


if __name__ == "__main__":
    text_only_folders = process_all_text_only_diagnosis()

