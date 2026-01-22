"""
EXECUTION ORDER: Step 2a (can run in parallel with Step 2b)

Extract diagnosis section including text and images from Word documents for first type patients (with images).
Outputs to /home/qianli/data/merged/<patient>/extracted_diagnosis_test/
"""
import zipfile
import re
import os
import shutil
from xml.etree import ElementTree as ET
from find_text_only_diagnosis import find_text_only_diagnosis

EXTRACTED_FOLDER_NAME = "extracted_diagnosis_test"

def extract_diagnosis_with_images(folder_path, output_base_dir):
    """
    Extract diagnosis section including text and images from a DOCX file.
    Groups text by numbered diagnosis points, with one text group per diagnosis point.
    """
    folder_name = os.path.basename(folder_path)
    output_dir = os.path.join(output_base_dir, folder_name, EXTRACTED_FOLDER_NAME)

    # skip if the output_dir already exists
    if os.path.exists(output_dir):
        print("Results dir already exists, skipping processing.")
        return None

    # Skip if this is a text-only diagnosis to avoid overwriting text-only outputs
    if find_text_only_diagnosis(folder_path):
        print(f"Skipping image extraction for text-only diagnosis: {folder_name}")
        return None

    # Always (re)create directory for extracted files
    if os.path.exists(output_dir):
        # Clear old contents
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    # Read DOCX file
    with zipfile.ZipFile(os.path.join(folder_path, "病历.docx"), 'r') as docx_zip:
        # Read main document XML
        xml_content = docx_zip.read('word/document.xml').decode('utf-8')
        
        # Read relationships file to map image IDs to file paths
        rels_content = docx_zip.read('word/_rels/document.xml.rels').decode('utf-8')
        rels_root = ET.fromstring(rels_content)
        
        # Build mapping of relationship IDs to image file paths
        image_id_map = {}
        ns = {'r': 'http://schemas.openxmlformats.org/package/2006/relationships'}
        for rel in rels_root.findall('r:Relationship', namespaces=ns):
            if 'image' in rel.get('Type'):
                image_id_map[rel.get('Id')] = f"word/{rel.get('Target')}"
        
        # Parse main document XML
        root = ET.fromstring(xml_content)
        ns = {
            'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
            'v': 'urn:schemas-microsoft-com:vml'
        }
        
        # Store extracted content
        text_groups = []  # List of text groups (one per diagnosis point)
        current_group = []  # Current text group being collected
        image_data = []  # Extracted image binary data
        in_diagnosis = False  # Flag for being in diagnosis section
        found_first_image = False  # Flag for first image found
        
        # Regex patterns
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
                
            # Process images
            if tag == 'pict':
                imagedata = elem.find('.//v:imagedata', namespaces=ns)
                if imagedata is not None:
                    rid = imagedata.get('{{{0}}}id'.format(
                        'http://schemas.openxmlformats.org/officeDocument/2006/relationships'))
                    if rid and rid in image_id_map:
                        if current_group:
                            text_groups.append("、".join(current_group))
                            current_group = []
                        found_first_image = True
                        
                        image_path = image_id_map[rid]
                        try:
                            img_data = docx_zip.read(image_path)
                            image_data.append(img_data)
                            
                            img_num = len(os.listdir(output_dir)) + 1
                            img_path = os.path.join(output_dir, f"diagnosis_img_{img_num}.png")
                            with open(img_path, "wb") as img_file:
                                img_file.write(img_data)  # overwrites if exists
                        except KeyError:
                            print(f"找不到图像资源: {image_path}")
            
            elif tag == 't' and text and found_first_image:
                if number_pattern.match(text):
                    if current_group:
                        text_groups.append("、".join(current_group))
                        current_group = []
                elif text not in ["", "、", "。"]:
                    if "、" in text:
                        current_group.extend([t.strip() for t in text.split("、") if t.strip()])
                    else:
                        current_group.append(text)
    
    if current_group:
        text_groups.append("、".join(current_group))
    
    # Save the text groups to a file
    save_diagnosis_text_groups(output_dir, text_groups)
    
    return {
        'text_groups': text_groups,
        'image_data': image_data,
        'image_files': [
            os.path.join(output_dir, f) for f in sorted(os.listdir(output_dir))
        ],
        'output_dir': output_dir
    }

def save_diagnosis_text_groups(output_dir, text_groups):
    """
    Saves the extracted diagnosis text groups to a text file.
    Always overwrites the file if it exists.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    txt_file = os.path.join(output_dir, "diagnosis_groups.txt")
    with open(txt_file, 'w', encoding='utf-8') as f:  # overwrite always
        for i, group in enumerate(text_groups):
            f.write(f"{group}\n")
    return txt_file

main_folder = "/data/training_data/AI_Caries_raw_data"
output_base = "/home/qianli/data/merged"
os.makedirs(output_base, exist_ok=True)

subfolders = [f.name for f in os.scandir(main_folder) if f.is_dir() and not f.name.startswith('.')]
# print(subfolders)
for subfolder in subfolders:
    folder_path = os.path.join(main_folder, subfolder)
    print("*"*40)
    print(f"Processing folder: {folder_path}")
    
    # Check if 病历.docx exists before processing
    docx_file = os.path.join(folder_path, "病历.docx")
    if not os.path.exists(docx_file):
        print(f"Skipping {subfolder}: 病历.docx not found")
        continue

    # Skip text-only cases early to avoid overwriting text-only outputs
    if find_text_only_diagnosis(folder_path):
        print(f"Skipping text-only diagnosis folder: {subfolder}")
        continue
        
    result = extract_diagnosis_with_images(folder_path, output_base)

    if result:
        print("===== 诊断文本分组 =====")
        print(result['text_groups'])
        output_file = save_diagnosis_text_groups(result['output_dir'], result['text_groups'])
        print(f"诊断文本分组已保存至: {output_file}")
        print("\n===== 提取的图像 =====")
        if result['image_files']:
            for img_path in result['image_files']:
                print(f"保存于: {img_path}")
        else:
            print("未找到诊断图像")
    else:
        print("Diagnosis section has been extracted.")
