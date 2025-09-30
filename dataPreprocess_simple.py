import os
import json
import pandas as pd
import PyPDF2
import re
import camelot
import tabula
import pdfplumber
from typing import List, Dict, Any

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 512))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))

def is_valid_table(df: pd.DataFrame) -> bool:
    if df is None or df.empty:
        return False
    if len(df) < 2 or len(df.columns) < 2:
        return False
    
    # Count numeric cells
    numeric_cells = df.applymap(lambda x: bool(re.search(r'\d', str(x))) if pd.notna(x) else False)
    numeric_ratio = numeric_cells.sum().sum() / (df.shape[0]*df.shape[1])
    
    # Skip tables with numeric ratio < 0.3
    if numeric_ratio < 0.3:
        return False
    
    # Skip tables with first column almost entirely text (likely figure caption)
    first_col = df.iloc[:,0].astype(str)
    if first_col.str.contains(r'[a-zA-Z]{5,}').sum() / len(first_col) > 0.6:
        return False
    
    return True

def clean_existing_tables(extracted_tables_dir: str = "extracted_tables"):
    """Clean up existing extracted tables by removing invalid ones."""
    if not os.path.exists(extracted_tables_dir):
        print(f"Directory {extracted_tables_dir} does not exist.")
        return
    
    print(f"Cleaning existing tables in {extracted_tables_dir}...")
    
    removed_count = 0
    kept_count = 0
    
    for filename in os.listdir(extracted_tables_dir):
        if filename.endswith('.csv'):
            filepath = os.path.join(extracted_tables_dir, filename)
            try:
                df = pd.read_csv(filepath)
                if not is_valid_table(df):
                    os.remove(filepath)
                    removed_count += 1
                    print(f"  - Removed invalid table: {filename}")
                else:
                    kept_count += 1
                    print(f"  - Kept valid table: {filename}")
            except Exception as e:
                print(f"  - Error processing {filename}: {e}")
                os.remove(filepath)
                removed_count += 1
    
    print(f"Cleanup complete: {kept_count} tables kept, {removed_count} tables removed.")
    return kept_count, removed_count



def extract_tables_from_pdf(pdf_path: str, pdf_number: str, output_dir: str = "extracted_tables") -> List[str]:
    """Extract tables from PDF using multiple methods and save as CSV files."""
    
    os.makedirs(output_dir, exist_ok=True)
    
    table_files = []
    
    try:
        # # Method 1: Using Tabula
        try:
            tables_tabula = tabula.read_pdf(pdf_path, pages='all', multiple_tables=True)
            for i, table in enumerate(tables_tabula):
                if is_valid_table(table):
                    filename = f"{pdf_number}_tabula_table_{i}.csv"
                    filepath = os.path.join(output_dir, filename)
                    table.to_csv(filepath, index=False)
                    table_files.append(filepath)
                    print(f"    - Tabula extracted valid table {i}: {table.shape}")
        except Exception as e:
            print(f"    - Tabula failed: {str(e)}")
        
        # Method 2: Using pdfplumber for more complex table detection
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    tables = page.extract_tables()
                    for table_num, table in enumerate(tables):
                        if table and len(table) > 1 and len(table[0]) > 1:
                            # Convert to DataFrame
                            df = pd.DataFrame(table[1:], columns=table[0])
                            # Remove empty rows and columns
                            df = df.dropna(how='all').dropna(axis=1, how='all')
                            
                            if is_valid_table(df):
                                filename = f"{pdf_number}_pdfplumber_page_{page_num}_table_{table_num}.csv"
                                filepath = os.path.join(output_dir, filename)
                                df.to_csv(filepath, index=False)
                                table_files.append(filepath)
                                print(f"    - PDFplumber extracted valid table from page {page_num+1}: {df.shape}")
        except Exception as e:
            print(f"    - PDFplumber failed: {str(e)}")
            
    except Exception as e:
        print(f"    - Table extraction failed for {pdf_path}: {str(e)}")
    
    return table_files

def clean_and_merge_tables(table_files: List[str], pdf_number: str, output_dir: str = "merged_tables") -> str:
    """Clean and merge similar tables, remove duplicates."""
    
    if not table_files:
        return None
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Read all tables
    tables = []
    for file in table_files:
        try:
            df = pd.read_csv(file)
            # Basic cleaning
            df = df.dropna(how='all').dropna(axis=1, how='all')
            if len(df) > 0:
                tables.append(df)
        except Exception as e:
            print(f"    - Failed to read {file}: {str(e)}")
    
    if not tables:
        return None
    
    # Remove duplicate tables based on shape and content similarity
    unique_tables = []
    for table in tables:
        is_duplicate = False
        for existing in unique_tables:
            if (table.shape == existing.shape and 
                table.fillna('').astype(str).equals(existing.fillna('').astype(str))):
                is_duplicate = True
                break
        if not is_duplicate:
            unique_tables.append(table)
    
    # Save unique tables
    merged_file = os.path.join(output_dir, f"{pdf_number}_all_tables.csv")
    
    if len(unique_tables) == 1:
        unique_tables[0].to_csv(merged_file, index=False)
    else:
        # Concatenate all unique tables with separators
        combined_df = pd.DataFrame()
        for i, table in enumerate(unique_tables):
            if i > 0:
                # Add separator row
                separator = pd.DataFrame([['---TABLE_SEPARATOR---'] * table.shape[1]], 
                                       columns=table.columns)
                combined_df = pd.concat([combined_df, separator], ignore_index=True)
            combined_df = pd.concat([combined_df, table], ignore_index=True)
        
        combined_df.to_csv(merged_file, index=False)
    
    print(f"    - Merged {len(unique_tables)} unique tables into {merged_file}")
    return merged_file


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract text from PDF file."""
    try:
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
        return text.strip()
    except Exception as e:
        print(f"Error reading {pdf_path}: {e}")
        return ""

def extract_abstract_and_results(text: str) -> Dict[str, str]:
    """Extract abstract and results/conclusion sections from text."""
    text = text.lower()
    sections = {"abstract": "", "results": ""}
    
    # Patterns to find abstract
    abstract_patterns = [
        r'abstract\s*[:\-]?\s*(.*?)(?=\n\s*(?:introduction|keywords|1\.|background|methods))',
        r'abstract\s*[:\-]?\s*(.*?)(?=\n\s*[A-Z][a-z]+)',
        r'abstract\s*[:\-]?\s*(.*?)(?=\n\n)'
    ]
    
    # Patterns to find results/conclusion
    results_patterns = [
        r'(?:results?|conclusion|conclusions?|findings?)\s*[:\-]?\s*(.*?)(?=\n\s*(?:references|acknowledgments|discussion|limitations))',
        r'(?:results?|conclusion|conclusions?|findings?)\s*[:\-]?\s*(.*?)(?=\n\s*[A-Z][a-z]+)',
        r'(?:results?|conclusion|conclusions?|findings?)\s*[:\-]?\s*(.*?)(?=\n\n)'
    ]
    
    # Extract abstract
    for pattern in abstract_patterns:
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        if match:
            sections["abstract"] = match.group(1).strip()
            break
    
    # Extract results/conclusion
    for pattern in results_patterns:
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        if match:
            sections["results"] = match.group(1).strip()
            break
    
    return sections

def clean_text(text: str) -> str:
    """Clean and normalize text."""
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s\.\,\;\:\!\?\-\(\)]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def chunk_text(text: str, chunk_size: int = None, overlap: int = None) -> List[str]:
    """Split text into overlapping chunks using environment variables."""
    if chunk_size is None:
        chunk_size = CHUNK_SIZE
    if overlap is None:
        overlap = CHUNK_OVERLAP
    
    if not text or len(text) < chunk_size:
        return [text] if text else []
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        
        if end < len(text):
            for i in range(end, max(start + chunk_size - 100, start), -1):
                if text[i] in '.!?':
                    end = i + 1
                    break
        
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        
        start = end - overlap
        if start <= 0 or start >= len(text):
            break
    
    return chunks

def process_pdfs_and_tables(pdfs_dir: str, tables_dir: str, output_file: str):
    """Process all PDFs and extract abstract, results, and tables."""
    
    print(f"Using CHUNK_SIZE: {CHUNK_SIZE}, CHUNK_OVERLAP: {CHUNK_OVERLAP}")
    
    pdf_files = [f for f in os.listdir(pdfs_dir) if f.endswith('.pdf')]
    pdf_files = sorted(pdf_files, key=lambda x: int(re.findall(r'\d+', x)[0]) if re.findall(r'\d+', x) else 0)
    
    print(f"Found {len(pdf_files)} PDF files")
    
    result_data = []
    
    for pdf_file in pdf_files:
        print(f"Processing {pdf_file}...")
        
        pdf_path = os.path.join(pdfs_dir, pdf_file)
        pdf_number = pdf_file.replace('.pdf', '').replace('.pdf.pdf', '')
        
        # Extract text from PDF
        raw_text = extract_text_from_pdf(pdf_path)
        
        if not raw_text:
            print(f"No text extracted from {pdf_file}")
            continue
        
        # Extract abstract and results sections
        sections = extract_abstract_and_results(raw_text)
        
        combined_text = ""
        if sections["abstract"]:
            combined_text += sections["abstract"] + " "
        if sections["results"]:
            combined_text += sections["results"]
        
        cleaned_text = clean_text(combined_text) if combined_text else ""
        
        text_chunks = []
        
        if cleaned_text:
            chunks = chunk_text(cleaned_text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
            text_chunks = chunks  
        
        # Extract tables from PDF
        print(f"  Extracting tables from {pdf_file}...")
        table_files = extract_tables_from_pdf(pdf_path, pdf_number)
        
        document_entry = {
            "pdf_name": pdf_file,
            "pdf_number": pdf_number,
            "text_chunks": text_chunks,
            "table_files": table_files, 
            "num_tables_extracted": len(table_files)
        }
        
        result_data.append(document_entry)
        print(f"  - Extracted {len(text_chunks)} text chunks and {len(table_files)} tables")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result_data, f, indent=2, ensure_ascii=False)
    
    print(f"\nProcessing complete!")
    print(f"Total PDFs processed: {len(result_data)}")
    print(f"Output saved to: {output_file}")
    
    total_chunks = sum(len(doc['text_chunks']) for doc in result_data)
    total_tables = sum(doc['num_tables_extracted'] for doc in result_data)
    
    print(f"\nSummary:")
    print(f"- Total text chunks: {total_chunks}")
    print(f"- Total tables extracted: {total_tables}")
   

if __name__ == "__main__":
    # Define paths
    print("Script STarted...")
    pdfs_directory = "pdfs"
    print(f"Current directory: {os.getcwd()}")
    print(f"PDFs directory exists: {os.path.exists(pdfs_directory)}")
    pdf_files = [f for f in os.listdir(pdfs_directory) if f.endswith('.pdf')]
    print(f"Found PDF files: {pdf_files}")
    tables_directory = "tables"  
    output_json_file = "chunked_data_simple.json"
    
    if not os.path.exists(pdfs_directory):
        print(f"Error: {pdfs_directory} directory not found!")
        exit(1)
    
    print("Step 1: Cleaning existing extracted tables...")
    clean_existing_tables("extracted_tables")
    
    print("\nStep 2: Processing PDFs...")
    process_pdfs_and_tables(pdfs_directory, tables_directory, output_json_file)
