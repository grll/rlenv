env web_testing:
    max_turns: 10

    runtime:
        type: compose
        compose_file: "compose/{{ task.metadata.stack }}.yml"
        main_service: "app"

    dataset:
        from: hf("my_org/web_tests")
        transform: {
            id: item.id,
            prompt: item.scenario,
            metadata: {stack: item.stack, expected: item.expected_behavior}
        }

    reset:
        prompt: |
            Test the web application at {{ runtime.main_url }}

            Scenario: {{ task.prompt }}

            Available actions:
            - NAVIGATE: <url>
            - CLICK: <selector>
            - TYPE: <selector> <text>
            - ASSERT: <condition>

    step:
        on regex_match(action, r"NAVIGATE: (.+)"):
            response = http_get(runtime.main_url + matched[1])
            observation: "Navigated. Status: " + str(response.status_code)
            done: false

        on regex_match(action, r"CLICK: (.+)"):
            response = http_post(runtime.main_url + "/click", {"selector": matched[1]})
            observation: "Clicked: " + matched[1]
            done: false

        on regex_match(action, r"TYPE: (\S+) (.+)"):
            response = http_post(runtime.main_url + "/type", {"selector": matched[1], "text": matched[2]})
            observation: "Typed into: " + matched[1]
            done: false

        on regex_match(action, r"ASSERT: (.+)"):
            result = eval_assertion(matched[1], state)
            observation: "Assertion " + ("passed" if result else "failed")
            reward: 1.0 if result else 0.0
            done: result

        default:
            observation: "Unknown action"
            done: false
