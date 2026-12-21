"""The two-turn protocol every model gets, Opus and the small model alike."""

def first_turn(request):
    return request + "\n\nReply with the Bob script only, in one ```pipe code block."

def repair_turn(feedback):
    return (feedback + "\n\nCheck this against the request. If anything is off (an error, a warning, a part that "
            "is not watertight, a wrong size, the wrong number of holes or pieces), fix it. Reply with the "
            "complete script again in one ```pipe code block, changed or not.")
