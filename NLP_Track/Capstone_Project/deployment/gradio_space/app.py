
# Create the Gradio interface

import gradio as gr

from inference import (
    classify_abstract,
    config,
    MODEL_TYPE,
    THRESHOLD
)


examples = [

    [
        "We propose a deep learning architecture "
        "for image segmentation and object detection "
        "in complex visual environments."
    ],

    [
        "This paper presents a transformer-based "
        "approach for multilingual machine translation "
        "and natural language understanding."
    ],

    [
        "We investigate adversarial malware detection "
        "and develop a robust cybersecurity framework "
        "for identifying previously unseen attacks."
    ],

    [
        "We introduce a reinforcement learning "
        "algorithm for sequential decision making "
        "under uncertainty."
    ],

    [
        "We study soil moisture and agricultural "
        "productivity under changing climate conditions."
    ]

]


with gr.Blocks(
    title="The Scientific Signal Desk"
) as demo:

    gr.Markdown(
        """
        # The Scientific Signal Desk

        ### Scientific Abstract Classification

        NLP Advanced Track — Epoch Zero Bootcamp

        Classify scientific abstracts into five
        computer science research categories.

        The system can abstain when prediction
        confidence is below a validation-selected threshold.
        """
    )

    gr.Markdown(

        f"""
        | Model Information | Value |
        |---|---|
        | Deployed Model | {MODEL_TYPE} |
        | Original Macro-F1 | {config['original_macro_f1']:.4f} |
        | Shifted Macro-F1 | {config['shifted_macro_f1']:.4f} |
        | Confidence Threshold | {THRESHOLD:.2%} |
        """

    )

    with gr.Row():

        with gr.Column(scale=3):

            abstract_input = gr.Textbox(

                label="Research Abstract",

                placeholder=(
                    "Paste your scientific abstract here..."
                ),

                lines=12

            )

            with gr.Row():

                classify_button = gr.Button(

                    "Classify Abstract",

                    variant="primary"

                )

                clear_button = gr.ClearButton()


        with gr.Column(scale=2):

            decision_output = gr.Markdown(

                value="Prediction will appear here."

            )

            confidence_output = gr.Label(

                label="Top 3 Category Predictions",

                num_top_classes=3

            )

    classify_button.click(

        fn=classify_abstract,

        inputs=abstract_input,

        outputs=[
            decision_output,
            confidence_output
        ]

    )

    clear_button.add([

        abstract_input,

        decision_output,

        confidence_output

    ])

    gr.Examples(

        examples=examples,

        inputs=abstract_input

    )

    gr.Markdown(
        """
        ### Supported Research Categories

        | Category | Research Area |
        |---|---|
        | cs.AI | Artificial Intelligence |
        | cs.CL | Natural Language Processing |
        | cs.CR | Cryptography and Security |
        | cs.CV | Computer Vision |
        | cs.LG | Machine Learning |

        ### Limitations

        This classifier supports only five research categories.
        Interdisciplinary abstracts may be difficult to classify.
        Confidence scores do not guarantee correctness.
        Out-of-domain inputs may still receive high confidence.

        Data source: arXiv API.
        """
    )


if __name__ == "__main__":

    demo.launch()
