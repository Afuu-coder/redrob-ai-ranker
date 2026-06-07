import zipfile
import xml.etree.ElementTree as ET
import sys

def read_docx(path):
    word_namespace = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
    para = word_namespace + 'p'
    text = word_namespace + 't'
    
    with zipfile.ZipFile(path) as docx:
        tree = ET.XML(docx.read('word/document.xml'))
        paragraphs = []
        for paragraph in tree.iter(para):
            texts = [node.text for node in paragraph.iter(text) if node.text]
            if texts:
                paragraphs.append(''.join(texts))
        return '\n'.join(paragraphs)

if __name__ == '__main__':
    with open(r'e:\Downloads\[PUB] India_runs_data_and_ai_challenge\[PUB] India_runs_data_and_ai_challenge\India_runs_data_and_ai_challenge\docs.txt', 'w', encoding='utf-8') as f:
        for arg in sys.argv[1:]:
            f.write(f"--- {arg} ---\n")
            f.write(read_docx(arg))
            f.write("\n======================================================\n\n")
