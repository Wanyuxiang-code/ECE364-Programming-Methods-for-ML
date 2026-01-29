import json
import argparse
import sys
import os

def extract_notebook_content(notebook_path):
    try:
        with open(notebook_path, 'r', encoding='utf-8') as f:
            nb = json.load(f)
    except Exception as e:
        print(f"Error reading notebook: {e}", file=sys.stderr)
        sys.exit(1)

    output_lines = []
    
    # Notebook metadata context
    output_lines.append(f"FileName: {os.path.basename(notebook_path)}")
    output_lines.append("="*40 + "\n")

    for index, cell in enumerate(nb.get('cells', [])):
        cell_type = cell.get('cell_type', 'unknown')
        cell_id = cell.get('id', f"index_{index}")
        
        output_lines.append(f"[CELL ID: {cell_id} | TYPE: {cell_type}]")
        
        source = "".join(cell.get('source', []))
        if not source.strip():
            source = "(Empty Cell)"
            
        output_lines.append(source)
        output_lines.append("-" * 20 + "\n")

    return "\n".join(output_lines)

def inject_annotations(notebook_path, annotations_path, output_path=None):
    try:
        with open(notebook_path, 'r', encoding='utf-8') as f:
            nb = json.load(f)
        
        with open(annotations_path, 'r', encoding='utf-8') as f:
            annotations = json.load(f)
    except Exception as e:
        print(f"Error reading inputs: {e}", file=sys.stderr)
        sys.exit(1)

    # Create a look-up for cell indices by ID
    cell_id_map = {cell.get('id'): i for i, cell in enumerate(nb['cells'])}
    
    # Sort annotations to handle insertion offsets correctly? 
    # Actually, simpler to insert from last to first if indices shifted, 
    # but since we insert by finding ID, we just need to be careful not to invalidate our map 
    # or just rebuild the list.
    
    # Better approach: Reconstruct the cells list
    new_cells = []
    
    # Group annotations by their target "insert_after" ID
    annotations_by_target = {}
    for note in annotations:
        target_id = note.get('insert_after_cell_id')
        if target_id:
            if target_id not in annotations_by_target:
                annotations_by_target[target_id] = []
            annotations_by_target[target_id].append(note)

    annotated_count = 0
    
    for cell in nb['cells']:
        new_cells.append(cell)
        cell_id = cell.get('id')
        
        if cell_id in annotations_by_target:
            for note in annotations_by_target[cell_id]:
                # Create a new Markdown cell
                markdown_content = note.get('markdown_content', '')
                if markdown_content:
                    new_cell = {
                        "cell_type": "markdown",
                        "metadata": {
                            "ai_generated": True,
                            "source_annotation": "active_tutor"
                        },
                        "source": [line + "\n" for line in markdown_content.splitlines()]
                    }
                    # Generate a random ID or just leave it (nbformat usually advises having one)
                    import uuid
                    new_cell['id'] = str(uuid.uuid4())[:8]
                    
                    new_cells.append(new_cell)
                    annotated_count += 1
    
    nb['cells'] = new_cells
    
    if not output_path:
        output_path = notebook_path.replace('.ipynb', '_annotated.ipynb')
        
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(nb, f, indent=1, ensure_ascii=False)
        print(f"Successfully injected {annotated_count} annotations.")
        print(f"Saved to: {output_path}")
    except Exception as e:
        print(f"Error writing output: {e}", file=sys.stderr)
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="ECE364 Notebook Manager")
    parser.add_argument('notebook', help="Path to the .ipynb file")
    parser.add_argument('--extract', action='store_true', help="Extract text content for AI")
    parser.add_argument('--inject', help="Path to JSON file containing annotations to inject")
    parser.add_argument('--output', help="Output path for injected notebook (default: <name>_annotated.ipynb)")

    args = parser.parse_args()

    if args.extract:
        content = extract_notebook_content(args.notebook)
        print(content)
    elif args.inject:
        inject_annotations(args.notebook, args.inject, args.output)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
