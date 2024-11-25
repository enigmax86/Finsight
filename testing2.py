from database import FinancialDatabase

def store_db_state():
    db = FinancialDatabase()
    db_state = db.get_all_reports() # list of Dict containing details of all the reports in the db 

    # print("hello")
    # print(db_state)
    # print("hello2")
    # state['db_state'] = db_state

    # return state
    return db_state

db_state = store_db_state()

for item in db_state:
    print(item , "\n")