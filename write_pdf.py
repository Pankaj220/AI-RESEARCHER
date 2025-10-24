# Step1: Install tectonic & Import deps
from langchain_core.tools import tool
from datetime import datetime
from pathlib import Path
import subprocess
import shutil

@tool
def render_latex_pdf(latex_content: str) -> str:
    """Render a LaTeX document to PDF.

    Args:
        latex_content: The LaTeX document content as a string

    Returns:
        Path to the generated PDF document
    """
    if shutil.which("tectonic") is None:
        raise RuntimeError(
            "tectonic is not installed. Install it first on your system."
        )

    try:
        # Step2: Create directory
        output_dir = Path("output").absolute()
        output_dir.mkdir(exist_ok=True)
        
        # Step3: Setup filenames
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        tex_filename = f"paper_{timestamp}.tex"
        pdf_filename = f"paper_{timestamp}.pdf"
        
        # Step4: Export as tex & pdf
        tex_file = output_dir / tex_filename
        tex_file.write_text(latex_content)
        
        # --- FIX: Added returncode check and timeout ---
        print(f"Attempting to compile {tex_filename} with tectonic...")
        result = subprocess.run(
                    ["tectonic", tex_filename, "--outdir", str(output_dir)],
                    cwd=output_dir,
                    capture_output=True,
                    text=True,
                    timeout=120 # Added a timeout of 120 seconds to prevent indefinite hang
                )
        
        # Check for compilation errors
        if result.returncode != 0:
            error_message = f"Tectonic failed with return code {result.returncode}. Stderr: {result.stderr}"
            print(error_message)
            # Raise an error so the agent doesn't get stuck
            raise RuntimeError(error_message)
        
        final_pdf = output_dir / pdf_filename
        if not final_pdf.exists():
            raise FileNotFoundError(f"PDF file was not generated at {final_pdf}. Tectonic output:\n{result.stdout}")

        print(f"Successfully generated PDF at {final_pdf}")
        return str(final_pdf)

    except subprocess.TimeoutExpired:
        error_message = "Tectonic process timed out after 120 seconds. Compilation failed."
        print(error_message)
        raise RuntimeError(error_message)
        
    except Exception as e:
        print(f"Error rendering LaTeX: {str(e)}")
        raise