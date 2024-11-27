import openai
from typing import Dict

# Set your OpenAI API key here
# openai.api_key = "your_openai_api_key"

def execute_task_and_get_result(task: str) -> Dict:
    """
    Takes a task description (e.g., 'average of 2, 4, and 5'), generates Python code using GPT-4's chat-based API,
    executes the code in a restricted environment, and returns the result in a human-readable format.
    """
    print(f"--- EXECUTE TASK: {task} ---")  # Log the task

    # Max number of retries in case of errors
    max_retries = 3

    # Variables to store previous error and code
    previous_code = ""
    previous_error = ""

    for attempt in range(1, max_retries + 1):
        print(f"Attempt {attempt}...")

        # 1. Generate Python code using GPT-4 API (chat-based model)
        try:
            # Construct the prompt dynamically, including the error and previous code (if any)
            prompt = f"Write Python code to perform the following task and store the result in a variable called 'result': {task}"

            # If there was a previous error and code, pass them to GPT-4 to fix or improve
            if previous_error:
                prompt = f"Previous error: {previous_error}\nPrevious code:\n{previous_code}\n\n" + prompt
                print(f"Reattempting with feedback: {prompt}")
            
            # Send a prompt to GPT-4 to generate Python code via the chat completion endpoint
            response = openai.ChatCompletion.create(
                model="gpt-4",  # Use GPT-4 model (chat-based)
                messages=[
                    {"role": "system", "content": "You are a Python code generator."},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=150,  # Adjust the token length as needed
                temperature=0.0,  # Less randomness, more deterministic output
            )

            # Extract the generated code from the API response
            code = response['choices'][0]['message']['content'].strip()

            if not code:
                return {"final_answer": "Error: No code generated."}

            cod = code.split("```python", 1)
            codee = cod[1].split("```", 1)
            print(f"Generated code: {codee[0]}")

            # Store the current generated code for the next attempt (if needed)
            previous_code = codee[0]

        except Exception as e:
            return {"final_answer": f"Error generating code: {str(e)}"}

        # 2. Execute the generated code in a restricted environment
        safe_globals = {
            # "__builtins__": None,  # Disable all built-in functions for security
            "result": None,  # Variable to hold the result
        }

        try:
            # Execute the generated code
            exec(codee[0], safe_globals)

            # Retrieve the result
            first_result = safe_globals.get("result", None)

            # Debugging step: print out what we get from safe_globals
            print(f"Execution result: {first_result}")

            if first_result is None:
                return {"final_answer": "Error: No result found."}

            # 3. Return the result in a human-readable format
            final_answer = f"The result of the task '{task}' is: {first_result}"

            # Return the final formatted answer
            return {"final_answer": final_answer}

        except Exception as e:
            # If there is an error in executing the code, print and handle the error
            print(f"Error during execution: {str(e)}")
            previous_error = str(e)  # Store the error for the next attempt

            # If it's the last attempt, return the error
            if attempt == max_retries:
                return {"final_answer": f"Error executing the task after {max_retries} attempts: {str(e)}"}

            # If not the last attempt, the loop will retry automatically with new context

    # If we reach here, it means all attempts failed
    return {"final_answer": f"Sorry, the task could not be completed after {max_retries} attempts."}

# Example usage
task = "What is year on year growth of NVIDIA?Year1:76 Year2:78 Year3:80 Year4:87"
result = execute_task_and_get_result(task)
print(result)  # This will print the final answer or error message
