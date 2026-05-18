# from pptx import Presentation
# from pptx.util import Inches, Pt
# from pptx.enum.text import PP_ALIGN

# # Create a presentation object
# prs = Presentation()

# # Slide 1: Title
# slide_layout_title = prs.slide_layouts[0]
# slide_title = prs.slides.add_slide(slide_layout_title)
# title = slide_title.shapes.title
# subtitle = slide_title.placeholders[1]
# title.text = "Generative AI for Anomaly Detection in Cloud Databases"
# subtitle.text = "Analysis, Research Gaps, and Project Implementation\nBased on Chakradhar Bandla's Research"

# # Slide 2: Work Done in the Original Paper
# slide_layout_bullet = prs.slide_layouts[1]
# slide_paper = prs.slides.add_slide(slide_layout_bullet)
# title_paper = slide_paper.shapes.title
# title_paper.text = "Original Work (Chakradhar Bandla, 2024)"
# body_paper = slide_paper.shapes.placeholders[1]
# tf_paper = body_paper.text_frame
# tf_paper.text = "The paper proposed a Variational Autoencoder (VAE) to detect anomalies in distributed cloud databases."
# p1 = tf_paper.add_paragraph()
# p1.text = "Key Contributions:"
# p1.level = 0
# p2 = tf_paper.add_paragraph()
# p2.text = "Implemented VAE to model 'normal' cloud metric behaviors."
# p2.level = 1
# p3 = tf_paper.add_paragraph()
# p3.text = "Outperformed traditional methods (Isolation Forests, K-Means) by 12-15%."
# p3.level = 1
# p4 = tf_paper.add_paragraph()
# p4.text = "Reported impressive metrics: ~98.2% Precision, ~97.5% Recall, ~97.8% F1-Score."
# p4.level = 1
# p5 = tf_paper.add_paragraph()
# p5.text = "Highlighted structural reconstruction error as the primary detection mechanism."
# p5.level = 1

# # Slide 3: Gaps Filled by Other Researchers
# slide_other_gaps = prs.slide_layouts[1]
# slide_other = prs.slides.add_slide(slide_other_gaps)
# title_other = slide_other.shapes.title
# title_other.text = "Gaps Addressed by Other Researchers"
# body_other = slide_other.shapes.placeholders[1]
# tf_other = body_other.text_frame
# tf_other.text = "Recent studies have expanded Generative AI anomaly detection in several directions:"
# p1 = tf_other.add_paragraph()
# p1.text = "Multi-Node Log Correlation:"
# p1.level = 0
# p2 = tf_other.add_paragraph()
# p2.text = "Researchers using the MultiLog (Apache IoTDB) dataset addressed the gap of single-node tracking by analyzing anomalies as they propagate across an entire cluster."
# p2.level = 1
# p3 = tf_other.add_paragraph()
# p3.text = "High-Dimensional Telemetry Scaling:"
# p3.level = 0
# p4 = tf_other.add_paragraph()
# p4.text = "Studies using the massive IBM Cloud Console datasets tackled the computational burden of processing 100k+ features simultaneously."
# p4.level = 1
# p5 = tf_other.add_paragraph()
# p5.text = "LLMs for Root Cause Analysis (RCA):"
# p5.level = 0
# p6 = tf_other.add_paragraph()
# p6.text = "Newest papers focus on not just detecting the anomaly via VAEs, but explaining *why* it happened using Large Language Models."
# p6.level = 1

# # Slide 4: The Gaps We Addressed
# slide_our_gaps = prs.slide_layouts[1]
# slide_our = prs.slides.add_slide(slide_our_gaps)
# title_our = slide_our.shapes.title
# title_our.text = "The Gaps We Filled (Our Project)"
# body_our = slide_our.shapes.placeholders[1]
# tf_our = body_our.text_frame
# tf_our.text = "We built a robust VAE implementation targeting real-world AWS RDS telemetry, directly addressing three core gaps:"
# p1 = tf_our.add_paragraph()
# p1.text = "1. Maintaining Data Quality:"
# p1.level = 0
# p2 = tf_our.add_paragraph()
# p2.text = "Replaced standard scaling with Scikit-Learn's RobustScaler to prevent massive noise spikes from distorting the VAE's baseline."
# p2.level = 1
# p3 = tf_our.add_paragraph()
# p3.text = "2. Adapting to Concept Drift (Rapid Changes):"
# p3.level = 0
# p4 = tf_our.add_paragraph()
# p4.text = "Implemented an Active Retraining Buffer. The model doesn't freeze; it fine-tunes itself every 300 steps on recent data to learn the 'new normal'."
# p4.level = 1
# p5 = tf_our.add_paragraph()
# p5.text = "3. Balancing Sensitivity & Specificity:"
# p5.level = 0
# p6 = tf_our.add_paragraph()
# p6.text = "Moved away from static limits. Implemented Dynamic Thresholding (EMA + Variance) paired with Diff-Clipping to catch sustained anomalies without triggering false alarms during permanent baseline shifts."
# p6.level = 1

# # Slide 5: Conclusion and Implementation Results
# slide_results = prs.slide_layouts[1]
# slide_res = prs.slides.add_slide(slide_results)
# title_res = slide_res.shapes.title
# title_res.text = "Our Architectural Achievements"
# body_res = slide_res.shapes.placeholders[1]
# tf_res = body_res.text_frame
# tf_res.text = "Summary of our local VAE Architecture Implementation:"
# p1 = tf_res.add_paragraph()
# p1.text = "Larger Contextual Window: Increased the temporal history size from 1 to 2 hours, allowing the generative model to understand deeper systemic patterns."
# p1.level = 0
# p2 = tf_res.add_paragraph()
# p2.text = "Automated Evaluation: Built an end-to-end evaluation script mapping VAE outputs directly to NAB (Numenta Anomaly Benchmark) ground truth labels."
# p2.level = 0
# p3 = tf_res.add_paragraph()
# p3.text = "Real-World Feasibility: Demonstrated that theoretical Generative AI approaches require significant dynamic tuning (concept drift adaptation) to survive actual, noisy cloud telemetry environments."
# p3.level = 0

# # Save the presentation
# prs.save("Cloud_Anomaly_Detection_Project.pptx")
# print("Presentation successfully generated as Cloud_Anomaly_Detection_Project.pptx")

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

# ==========================================
# Corporate Color Palette Definitions
# ==========================================
NAVY_BLUE = RGBColor(29, 53, 87)       
WHITE = RGBColor(255, 255, 255)        
CHARCOAL = RGBColor(51, 51, 51)        
ACCENT_BLUE = RGBColor(69, 123, 157)
LIGHT_GREY = RGBColor(240, 240, 245)

def apply_solid_background(slide, color_rgb):
    background = slide.background
    fill = background.fill
    fill.solid()
    fill.fore_color.rgb = color_rgb

def format_text(shape, font_size, color_rgb, bold=False):
    if not shape.has_text_frame:
        return
    for p in shape.text_frame.paragraphs:
        for run in p.runs:
            run.font.size = Pt(font_size)
            run.font.color.rgb = color_rgb
            run.font.bold = bold

def create_detailed_presentation():
    prs = Presentation()
    
    # ==========================================
    # Slide 1: Title Slide 
    # ==========================================
    title_slide_layout = prs.slide_layouts[0]
    slide1 = prs.slides.add_slide(title_slide_layout)
    apply_solid_background(slide1, NAVY_BLUE) 
    
    title1 = slide1.shapes.title
    subtitle1 = slide1.placeholders[1]
    
    title1.text = "Generative AI for Cloud Anomaly Detection"
    subtitle1.text = "Bridging Academic Research with Practical, Self-Tuning Deployments\n\nPresented by: [Your Name]"
    
    format_text(title1, 38, WHITE, bold=True)
    format_text(subtitle1, 18, ACCENT_BLUE)

    # ==========================================
    # Helper: Content Slide (Adjusted for heavy text)
    # ==========================================
    def add_detailed_content_slide(title_text, bullet_paragraphs):
        layout = prs.slide_layouts[1] 
        slide = prs.slides.add_slide(layout)
        apply_solid_background(slide, WHITE) 
        
        # Style Title
        title_shape = slide.shapes.title
        title_shape.text = title_text
        format_text(title_shape, 28, NAVY_BLUE, bold=True) # Slightly smaller title for more room
        
        # Style Detailed Bullet Paragraphs
        body_shape = slide.placeholders[1]
        tf = body_shape.text_frame
        
        # First paragraph
        tf.text = bullet_paragraphs[0]
        tf.paragraphs[0].runs[0].font.color.rgb = CHARCOAL
        tf.paragraphs[0].runs[0].font.size = Pt(15) # Optimized for detailed reading
        tf.paragraphs[0].space_after = Pt(12) 
        
        # Remaining paragraphs
        for point in bullet_paragraphs[1:]:
            p = tf.add_paragraph()
            p.text = point
            p.level = 0
            p.space_after = Pt(12)
            if len(p.runs) > 0:
                p.runs[0].font.color.rgb = CHARCOAL
                p.runs[0].font.size = Pt(15)

    # ==========================================
    # Helper: Table Slide
    # ==========================================
    def add_table_slide(title_text, table_data, footnote):
        layout = prs.slide_layouts[5] 
        slide = prs.slides.add_slide(layout)
        apply_solid_background(slide, WHITE)
        
        title_shape = slide.shapes.title
        title_shape.text = title_text
        format_text(title_shape, 28, NAVY_BLUE, bold=True)
        
        # Table configuration
        rows = len(table_data)
        cols = len(table_data[0])
        left = Inches(0.5)
        top = Inches(1.8)
        width = Inches(9.0)
        height = Inches(0.6 * rows)
        
        table_shape = slide.shapes.add_table(rows, cols, left, top, width, height)
        table = table_shape.table
        
        for row_idx, row_data in enumerate(table_data):
            for col_idx, cell_data in enumerate(row_data):
                cell = table.cell(row_idx, col_idx)
                cell.text = cell_data
                for paragraph in cell.text_frame.paragraphs:
                    for run in paragraph.runs:
                        run.font.size = Pt(14)
                        if row_idx == 0: 
                            run.font.bold = True
                            run.font.color.rgb = WHITE
                            cell.fill.solid()
                            cell.fill.fore_color.rgb = NAVY_BLUE
                        else: 
                            run.font.color.rgb = CHARCOAL
                            if row_idx % 2 == 0:
                                cell.fill.solid()
                                cell.fill.fore_color.rgb = LIGHT_GREY
                                
        # Add Footnote text box below table
        txBox = slide.shapes.add_textbox(Inches(0.5), top + height + Inches(0.5), Inches(9.0), Inches(1.5))
        tf = txBox.text_frame
        tf.text = footnote
        tf.paragraphs[0].runs[0].font.size = Pt(14)
        tf.paragraphs[0].runs[0].font.color.rgb = CHARCOAL

    # ==========================================
    # Slide Sequence Generation (Highly Detailed)
    # ==========================================
    
    # 1. Paper
    add_detailed_content_slide(
        "1. Core Academic Framework",
        [
            "Primary Literature: This project is grounded in the paper 'Harnessing Generative AI for Anomaly Detection in Distributed Cloud Databases' authored by Chakradhar Bandla, published in the Journal of Electrical Systems (2024).",
            "Technological Paradigm Shift: The paper introduces a shift away from traditional, rigid monitoring tools. Instead of attempting to define all possible failure states (which are infinite), the author proposes using Variational Autoencoders (VAEs).",
            "Generative Mechanism: VAEs are utilized to learn the underlying, highly complex probability distributions of a perfectly healthy database. By establishing this generative baseline, any incoming telemetry data that deviates from the learned structural norm is mathematically flagged as an anomaly."
        ]
    )

    # 2. Background
    add_detailed_content_slide(
        "2. Background & Industry Context",
        [
            "The Scale Problem: Modern distributed cloud databases execute millions of transactions across highly dynamic, auto-scaling infrastructure. Manual monitoring by human engineers is no longer feasible due to the sheer volume of high-dimensional telemetry data.",
            "Failure of Legacy Systems: Traditional monitoring tools rely on rigid, static thresholds (e.g., 'Alert if CPU > 90%') or basic machine learning algorithms like K-Means. These systems fail to capture the complex, non-linear relationships and cascading effects inherent in modern cloud architecture.",
            "The Need for Intelligence: There is a critical, ongoing industry requirement for self-tuning, intelligent mechanisms capable of recognizing subtle, zero-day indicators of system failure, network intrusions, or resource exhaustion long before a catastrophic outage occurs."
        ]
    )

    # 3. Findings and Results (Table Slide)
    table_content = [
        ["Detection Model", "Methodology Focus", "Precision", "F1-Score"],
        ["Traditional (Isolation Forest)", "Data Partitioning / Outlier Isolation", "~83.5%", "~82.1%"],
        ["Traditional (K-Means)", "Distance-based Spatial Clustering", "~86.2%", "~85.4%"],
        ["Proposed VAE (Generative AI)", "Probabilistic Reconstruction Error", "~98.2%", "~97.8%"]
    ]
    add_table_slide(
        "3. Findings and Analytical Results", 
        table_content, 
        "Note: The VAE model significantly outperforms legacy linear models because it utilizes deep neural networks capable of compressing and reconstructing non-linear telemetry patterns. The theoretical precision of 98.2% proves that structural reconstruction error is a highly superior metric for cloud anomaly detection."
    )

    # 4. Conclusions of Paper
    add_detailed_content_slide(
        "4. Key Conclusions of the Paper",
        [
            "Superiority of Generative Models: The research definitively proves that Generative AI models can successfully map the complex probability distributions of healthy system operations, vastly outperforming legacy models by a margin of 12-15%.",
            "The Power of Reconstruction Error: Rather than looking for specific viral signatures, the AI attempts to 'reconstruct' incoming data based on its training. If it cannot reconstruct the data accurately, the resulting 'reconstruction error' serves as an incredibly sensitive and accurate flag for anomalies.",
            "Broader Industry Applicability: Beyond simple cloud maintenance, the paper concludes that this generative approach is highly transferable, offering massive potential for proactive cybersecurity (intrusion detection), financial fraud prevention, and real-time healthcare monitoring."
        ]
    )

    # 5. Research Gap
    add_detailed_content_slide(
        "5. Identified Research Gaps for Production Deployment",
        [
            "Vulnerability to Noise (Data Quality): Academic datasets are often perfectly clean. In a real cloud environment, training data contains natural, extreme spikes. If a theoretical model trains on this 'dirty' data, it learns those spikes as normal behavior, completely ruining its predictive baseline.",
            "Susceptibility to Concept Drift: Cloud environments scale elastically. An anomalous traffic spike yesterday might become the normal baseline today due to a product launch. A static VAE model cannot adapt to these permanent shifts and quickly becomes obsolete.",
            "Ineffective Static Thresholds (Alert Fatigue): Relying on a hardcoded error threshold limits the model's specificity. It forces a trade-off between missing subtle threats (low sensitivity) and triggering thousands of false-positive alarms during natural, harmless server volatility."
        ]
    )

    # 6. What Limitations We Address
    add_detailed_content_slide(
        "6. Addressing the Limitations (Our Implementation)",
        [
            "Ensuring Data Quality via Robust Scaling: To protect the VAE's baseline, we engineered the pipeline to utilize Scikit-Learn’s RobustScaler. By prioritizing the median and interquartile range over the mean, it mathematically filters extreme cloud spikes out of the initial training data.",
            "Defeating Concept Drift via Active Retraining: We transitioned the model from static to dynamic by engineering an 'Active Retraining Buffer'. Every 200 operational steps, the system caches recent, verified 'normal' telemetry data and fine-tunes its neural network weights to seamlessly learn the evolving cloud environment.",
            "Balancing Sensitivity via Dynamic Thresholding: We replaced static alerts with Exponential Moving Variance (EMV). This dynamic threshold acts elastically—stretching to accommodate natural periods of high server volatility without triggering false alarms, and tightening during quiet periods to catch subtle, low-level threats."
        ]
    )

    # 7. Roadmap
    add_detailed_content_slide(
        "7. Project Engineering Roadmap",
        [
            "Phase 1 - Real-World Data Acquisition: We rejected synthetic lab data in favor of the Numenta Anomaly Benchmark (NAB), specifically ingesting live, highly chaotic AWS Relational Database Service (RDS) CloudWatch metrics.",
            "Phase 2 - Custom Neural Architecture: We developed a custom PyTorch Variational Autoencoder, hand-coding the neural network layers to specifically optimize for sequential, time-series telemetry processing rather than static images.",
            "Phase 3 - Streaming Inference Pipeline: We fundamentally shifted the architecture from academic batch-processing to live streaming inference, guaranteeing the model evaluates data sequentially as it would in a live production server room.",
            "Phase 4 - Adaptive Loop Integration: We successfully integrated the RobustScaler, Active Retraining Buffer, and EMV Dynamic Thresholding to create a fully self-healing, adaptive monitoring ecosystem."
        ]
    )

    # 8. References
    add_detailed_content_slide(
        "8. References",
        [
            "Bandla, C. (2024). Harnessing Generative AI for Anomaly Detection in Distributed Cloud Databases. Journal of Electrical Systems, 20(11s).",
            "Numenta Anomaly Benchmark (NAB). Real AWS Cloudwatch Dataset: rds_cpu_utilization_cc0c53.csv.",
            "PyTorch Core Documentation: Sequences, Tensors, and Variational Autoencoders (pytorch.org)."
        ]
    )

    # ==========================================
    # Save and Output
    # ==========================================
    filename = "Comprehensive_Cloud_Anomaly_Presentation.pptx"
    prs.save(filename)
    print(f"\nSuccess! Highly detailed presentation generated as: {filename}")

if __name__ == '__main__':
    create_detailed_presentation()